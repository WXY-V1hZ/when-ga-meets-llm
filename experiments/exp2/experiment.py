from contextlib import ExitStack
from threading import Lock
from copy import deepcopy
import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import argparse
import hashlib
import inspect
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

from ga.records import MODEL
from ga.tsp import order_crossover, invert

DEFAULT_API_JOBS = 2500  # deepseek-flash account limit
DEFAULT_JOBS = min(16, getattr(os, "process_cpu_count", os.cpu_count)() or 1)
MAX_TOKENS = 32768
QUICK = {
    "design": ("eil51 st70", [20], 240),
    "validation": ("eil76", [30], 960),
}
STAGES = {
    "design": ("eil51 st70 kroA100 pr107", range(20, 22), 2400),
    "validation": ("eil76 kroB100 ch130", range(30, 33), 9599),
    "test": ("berlin52 pr76 rat99 kroC100 kroD100 eil101 lin105", range(40, 45), 9599),
}
LINES = ("crossover", "mutate")
GROUPS = ("Independent", "Evolved")


_locks = {}
_lock = Lock()


def cached(path, compute):
    # Identical operators from different groups can reach the same run together.
    with _lock:
        mutex = _locks.setdefault(path, Lock())
    with mutex:
        return _cached(path, compute)


def _cached(path, compute):
    if not path.exists():
        value = compute()
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".partial")
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
        temp.replace(path)
    return json.loads(path.read_text())


def worker(line, source, limit=5, **params):
    job = dict(line=line, source=source, limit=limit, **params)
    try:
        proc = subprocess.run([sys.executable, "-s", "-m", "experiments.exp2.worker"],
                              input=json.dumps(job), capture_output=True, text=True,
                              env={"PYTHONHASHSEED": "0"}, timeout=limit * 2 + 3)
    except subprocess.TimeoutExpired:
        return {"error": "wall timeout"}
    if proc.returncode:
        if proc.returncode < 0 and source is not None:
            return {"error": f"signal {-proc.returncode}"}
        raise RuntimeError(proc.stderr[-1000:] or "worker unavailable")
    return json.loads(proc.stdout)


def baseline_code(line):
    fn = order_crossover if line == "crossover" else invert
    return inspect.getsource(fn).replace(fn.__name__, line).replace(": Tour", "").replace(
        ": Random", "").replace(" -> Tour", "")


def fixture(line, index):
    prefix = baseline_code(line).splitlines()[0] + "\n    "
    first = "a" if line == "crossover" else "tour"
    return (baseline_code(line), prefix + "return " + first,
            prefix + "return " + first + "[:-1]",
            prefix + f"return {first}[::2] + {first}[1::2]")[index]


def prompt(line, parents):
    text = f"""为对称 TSP 设计一个不同于基线的 {line} 函数。先简述机制及退化情况，再给一个 python 代码块。
与下方函数签名一致。只使用 Python 内置容器和传入的 rng，禁止导入、外部状态、IO、局部搜索。
路线为 0 到 n-1 的排列元组，旋转反向等价，编号无几何意义，输出元组必须覆盖每个城市恰好一次。
种群16，二元锦标赛，单精英，交叉率0.9，变异率0.2，9599代。目标为降低最终路线长度。
另一算子固定为基线。基线代码：
{baseline_code('crossover')}
{baseline_code('mutate')}"""
    if parents:
        text += "\n改写此父本" if len(parents) == 1 else "\n融合两个父本的思路"
        for p in parents:
            text += "\n" + p["source"] + "\n设计集各实例 Gap%、相对人工差值及秒数：" + json.dumps(p["feedback"])
    return text


def generate(client, line, index, message):
    if client is None:
        return dict(raw=fixture(line, index), model="offline")
    start = perf_counter()
    response = client.chat.completions.create(
        model=MODEL, reasoning_effort="high", max_tokens=MAX_TOKENS, timeout=600,
        messages=[{"role": "user", "content": message}])
    return dict(finish_reason=response.choices[0].finish_reason, raw=response.choices[0].message.content or "", model=response.model,
                usage=response.usage.model_dump() if response.usage else None,
                seconds=perf_counter() - start)


def top(pool):
    unique = {}
    for p in pool:
        if "score" in p:
            unique.setdefault(p["digest"], p)
    return sorted(unique.values(), key=lambda p: (p["score"], p["number"]))[:2]


def select_parents(pool, index):
    best = top(pool)
    return [best[index]] if len(best) == 2 and index < 2 else best


def quality(pool, width=4):
    valid = [p for p in pool if "score" in p]
    scores = [p["score"] for p in valid]
    hashes = [p["digest"] for p in pool if "digest" in p]
    rounds = []
    for n in range(width, len(pool) + 1, width):
        batch = [p["score"] for p in pool[n-width:n] if "score" in p]
        best = top(pool[:n])
        rounds.append(dict(n=n, valid=len(batch), median=median(batch) if batch else None,
                           best=best[0]["score"] if best else None))
    return dict(rounds=rounds, legal_rate=len(hashes)/len(pool),
                duplicate_rate=(len(hashes)-len(set(hashes)))/len(pool),
                median=median(scores) if scores else None,
                span=[min(scores), max(scores)] if scores else None,
                beat_human=fmean(fmean(v[1] for v in p["feedback"].values()) < 0
                                 for p in valid) if valid else None)


class Experiment:
    def __init__(self, root, client, *, quick=False, jobs=DEFAULT_JOBS, api_jobs=DEFAULT_API_JOBS):
        self.root = root
        self.client = client
        self.quick = quick
        self.smoke = client is None
        self.jobs, self.api_jobs = jobs, api_jobs
        self.width, self.rounds = (2, 2) if quick else (4, 4)
        self.human = {}
        self.progress_lock = Lock()
        self.started = perf_counter()

    def log(self, text):
        elapsed = int(perf_counter() - self.started)
        print(f"[{elapsed//60:02}:{elapsed%60:02}] {text}", flush=True)

    def collect(self, label, futures, describe=None, transform=None):
        results = [None] * len(futures)
        pending = {future: i for i, future in enumerate(futures)}
        while pending:
            done, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            if not done:
                self.log(f"{label} 运行中，剩余 {len(pending)}/{len(results)}")
            for future in done:
                i = pending.pop(future)
                value = future.result()
                if describe:
                    self.log(f"{label} {len(results)-len(pending)}/{len(results)} {describe(i, value)}")
                results[i] = transform(i, value) if transform else value
        return results

    def runs(self, stage, candidate=None):
        names, seeds, generations = (QUICK if self.quick else STAGES)[stage]
        names = names.split()
        if self.smoke:
            names, seeds, generations = names[:1], seeds[:1], 12
        digest = candidate["digest"] if candidate else "Human"
        folder = self.root / "runs" / stage / digest

        def evaluate(item):
            name, seed = item
            key = f"{name}-{seed}"
            base = self.human.get(key)
            path = folder / (key + ".json")
            limit = max(5, math.ceil(base["seconds"] * 10)) if base else 120
            hit = path.exists()
            row = cached(path, lambda: worker(
                candidate["line"] if candidate else None, candidate["source"] if candidate else None,
                limit, instance=name, seed=seed, generations=generations))
            if "error" in row:
                if not candidate:
                    raise RuntimeError(row)
                if stage == "test":
                    row = dict(base, fallback=row["error"])
            return dict(row, instance=name, seed=seed, cached=hit)

        def describe(item, row):
            status = row.get("error") or row.get("fallback") or f"Gap {row['gap']:.2f}%"
            return f"{item[0]} seed={item[1]} {status}" + (" 缓存" if row["cached"] else "")

        items = [(name, seed) for name in names for seed in seeds]
        label = f"GA {stage} {digest[:8]} {generations}代"
        self.log(f"{label} 0/{len(items)}")
        rows = self.collect(label, [self.ga.submit(evaluate, item) for item in items],
                            lambda i, row: describe(items[i], row))
        if any("error" in r for r in rows):
            return []
        if not candidate:
            self.human.update({f"{r['instance']}-{r['seed']}": r for r in rows})
        self.log(f"{label} 平均 Gap {fmean(r['gap'] for r in rows):.2f}%")
        return rows

    def batch(self, line, folder, start, pool):
        def request(i):
            number = start + i
            parents = select_parents(pool, i) if folder.name == "Evolved" else []
            message = prompt(line, parents)
            if self.quick:
                message = message.replace("9599代", "960代")
            path = folder / f"{number:02}.json"
            hit = path.exists()

            def generate_once():
                output = generate(self.client, line, i, message)
                return dict(output, prompt=message, parents=[p["digest"] for p in parents])

            output = cached(path, generate_once)
            if output["prompt"] != message:
                raise ValueError("Prompt changed. Use a new output directory.")
            return dict(output, cached=hit)

        def describe(i, output):
            with self.progress_lock:
                self.completed += 1
                completed = self.completed
            usage = output.get("usage") or {}
            status = "缓存" if output["cached"] else output.get("finish_reason", "离线")
            if not output["raw"].strip():
                status += " 空回复"
            return (f"#{start+i} 总进度 {completed}/{self.total} {status} "
                    f"输出 {usage.get('completion_tokens', 0)} tokens {output.get('seconds', 0):.1f}s")

        label = f"{line}/{folder.parent.name} {folder.name} 第{start//self.width+1}轮"
        def score(i, output):
            p = self.propose(line, start+i, output["raw"])
            if "error" in p:
                self.log(f"{label} #{start+i} 淘汰 {p['error']} {p.get('detail', '')}")
            return p

        self.log(f"{label} 0/{self.width}")
        requests = [self.api.submit(request, i) for i in range(self.width)]
        scores = self.collect(label, requests, describe,
                              lambda i, out: self.scoring.submit(score, i, out))
        return self.collect(label + " 评分", scores)

    def propose(self, line, number, raw):
        if not raw.strip():
            return dict(line=line, number=number, source="", error="empty response")
        blocks = re.findall(r'```(?:python|py)?\s*\n(.*?)```', raw, re.S | re.I)
        source = blocks[0] if len(blocks) == 1 else raw
        p = dict(line=line, source=source, number=number)
        p.update(self.ga.submit(worker, line, source).result())
        if "error" not in p:
            self.design_base.result()
            rows = self.runs("design", p)
            if not rows:
                return dict(p, error="design run failed")
            p["score"] = fmean(r["gap"] for r in rows)
            p["feedback"] = {}
            for name in sorted({r["instance"] for r in rows}):
                subset = [r for r in rows if r["instance"] == name]
                gap = fmean(r["gap"] for r in subset)
                human = fmean(self.human[f"{name}-{r['seed']}"]["gap"] for r in subset)
                p["feedback"][name] = [gap, gap - human, fmean(r["seconds"] for r in subset)]
        return p

    def design(self, line, repeat):
        folder = self.root / line / str(repeat)
        shared = self.batches.submit(self.batch, line, folder / "shared", 1, [])
        independent = [self.batches.submit(self.batch, line, folder / "Independent",
                                           index * self.width + 1, [])
                       for index in range(1, self.rounds)]

        def select(group, pool):
            self.validation_base.result()
            finalists = top(pool)
            for p in finalists:
                rows = self.runs("validation", p)
                if rows:
                    p["validation"] = fmean(r["gap"] for r in rows)
            winner = min((p for p in finalists if "validation" in p),
                         key=lambda p: (p["validation"], p["number"]), default=None)
            if winner:
                winner["sha256"] = hashlib.sha256(winner["source"].encode()).hexdigest()
            cached(folder / group / "pool.json", lambda: pool)
            cached(folder / group / "quality.json", lambda: quality(pool, self.width))
            return winner

        def independent_winner():
            pool = deepcopy(shared.result())
            for batch in independent:
                pool.extend(batch.result())
            return select("Independent", pool)

        other = self.batches.submit(independent_winner)
        pool = deepcopy(shared.result())
        for index in range(1, self.rounds):
            pool.extend(self.batch(line, folder / "Evolved", index * self.width + 1, pool))
        evolved = select("Evolved", pool)
        return {"Independent": other.result(), "Evolved": evolved}

    def execute(self, lines, repeats, pilot):
        self.completed = 0
        self.total = len(lines) * repeats * (2 * self.rounds - 1) * self.width
        tasks = [(line, i) for line in lines for i in range(1, repeats + 1)]
        self.log(f"目录 {self.root} | 候选请求 {self.total}（含缓存） | API 上限 {self.api_jobs} | GA 并发 {self.jobs}")
        with ExitStack() as stack:
            def pool(n):
                return stack.enter_context(ThreadPoolExecutor(max_workers=n))

            # Separate orchestration from leaf tasks so waiting never consumes GA slots.
            self.ga = pool(self.jobs)
            self.api = pool(min(self.total, self.api_jobs))
            self.scoring = pool(min(32, self.total))
            self.batches = pool(len(tasks) * (self.rounds + 1))
            designs = pool(len(tasks) + 2)
            self.design_base = designs.submit(self.runs, "design")
            self.validation_base = designs.submit(self.runs, "validation")

            def freeze():
                futures = {f"{line}/{i}": designs.submit(self.design, line, i) for line, i in tasks}
                return {key: future.result() for key, future in futures.items()}

            frozen = cached(self.root / "frozen.json", freeze)
            self.design_base.result()
            self.validation_base.result()
            self.finish(frozen, pilot)
        self.log("全部任务完成")

    def finish(self, frozen, pilot):
        for key, groups in frozen.items():
            for group, p in groups.items():
                result = f"#{p['number']} 验证 Gap {p['validation']:.2f}%" if p else "无有效候选"
                self.log(f"{key} {group} {result}")
        if pilot:
            self.log("试运行完成，未使用测试集")
            return
        baseline = self.runs("test")
        report = {}
        tests = {}
        for groups in frozen.values():
            for p in groups.values():
                if p and hashlib.sha256(p["source"].encode()).hexdigest() != p["sha256"]:
                    raise ValueError("Frozen source changed")
                if p and p["digest"] not in tests:
                    tests[p["digest"]] = self.batches.submit(self.runs, "test", p)
        for key, groups in frozen.items():
            scores = {"Human": baseline}
            for group, p in groups.items():
                scores[group] = tests[p["digest"]].result() if p else [dict(r, fallback="design failed") for r in baseline]
            report[key] = summarize(scores)
        cached(self.root / "summary.json", lambda: report)
        for key, value in report.items():
            print(key, value["mean_gap"])


def summarize(scores):
    gaps = {g: [r["gap"] for r in rows] for g, rows in scores.items()}
    pairs = {}
    for a, b in (("Evolved", "Independent"), ("Independent", "Human"), ("Evolved", "Human")):
        diff = [x - y for x, y in zip(gaps[a], gaps[b])]
        by_instance = {}
        for row, delta in zip(scores[a], diff):
            by_instance.setdefault(row["instance"], []).append(delta)
        pairs[f"{a}-{b}"] = dict(by_instance={k: fmean(v) for k, v in by_instance.items()},
                                 mean=fmean(diff), wins=sum(x < 0 for x in diff),
                                 losses=sum(x > 0 for x in diff), differences=diff)
    return dict(mean_gap={g: fmean(v) for g, v in gaps.items()}, pairs=pairs,
                fallbacks={g: sum("fallback" in r for r in rows) for g, rows in scores.items()},
                mean_seconds={g: fmean(r["seconds"] for r in rows) for g, rows in scores.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "quick", "pilot", "formal"])
    parser.add_argument("--line", choices=LINES)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=DEFAULT_JOBS, help="并行 GA 进程数")
    parser.add_argument("--api-jobs", type=int, default=DEFAULT_API_JOBS, help="全局模型请求并发上限（默认 %(default)s）")
    args = parser.parse_args()
    if min(args.jobs, args.api_jobs) < 1:
        parser.error("并发数必须为正整数")
    pilot = args.mode in ("quick", "pilot")
    lines = [args.line] if args.line else (["crossover"] if pilot else list(LINES))
    root = args.out or Path("results/exp2") / f"{args.mode}-{MAX_TOKENS}" / (args.line or "default")
    config = dict(mode=args.mode, lines=lines, model=MODEL, max_tokens=MAX_TOKENS)
    if cached(root / "config.json", lambda: config) != config:
        parser.error("output directory belongs to another configuration")
    client = None
    if args.mode != "smoke":
        from ga.batch import connect
        try:
            client = connect()
        except KeyError:
            parser.error("Set DEEPSEEK_API_KEY in the environment or .env")
    exp = Experiment(root, client, quick=args.mode == "quick", jobs=args.jobs, api_jobs=args.api_jobs)
    exp.execute(lines, 3 if args.mode == "formal" else 1, pilot)


if __name__ == "__main__":
    main()
