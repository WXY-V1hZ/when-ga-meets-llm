# 实验提示词对照

## 实验一 · 在线调参

系统模板来自 ga/prompts.py。运行时填入城市数和种群大小，每周期另传状态 JSON 及历史反馈，强制调用 adjust_parameters。

~~~text
你是遗传算法在线控制器，目标是在预算结束时最小化最优路线长度。
{cities} 城市对称欧几里得 TSP，种群 {size}，二元锦标赛选择，保留一个精英。其余子代独立尝试顺序交叉（OX）和片段逆转变异，直接进入下一代。参考交叉率 0.9，变异率 0.2。
根据当前状态与历史反馈设置下一周期的交叉概率和变异概率。
generation、remaining、progress 分别为当前代数、剩余代数、已用预算比例。
duration 是本次决策生效的代数。best、mean 是最优和平均路径长度。
fitness_cv 是路径长度的总体标准差除以均值，diversity 是路线间平均无向边差异比例。
stagnation 是距最优值上次严格下降的代数。
上一周期的 best_improvement、mean_improvement 是相对降幅，正数表示改善；
diversity_change 是多样性终值减初值，improvement_count 是刷新最优值的次数。
初始状态没有上一周期。所有比例均用小数表示。
每次只调用一次 adjust_parameters。strategy 选 explore（探索）、exploit（开发）
或 maintain（维持），用简短中文 reason 说明依据。
~~~

## 实验二 · 交叉独立生成

[请求记录](../results/exp2/formal-32768/default/crossover/1/Independent/05.json)

~~~text
为对称 TSP 设计一个不同于基线的 crossover 函数。先简述机制及退化情况，再给一个 python 代码块。
与下方函数签名一致。只使用 Python 内置容器和传入的 rng，禁止导入、外部状态、IO、局部搜索。
路线为 0 到 n-1 的排列元组，旋转反向等价，编号无几何意义，输出元组必须覆盖每个城市恰好一次。
种群16，二元锦标赛，单精英，交叉率0.9，变异率0.2，9599代。目标为降低最终路线长度。
另一算子固定为基线。基线代码：
def crossover(a, b, rng):
    start, end = sorted(rng.sample(range(len(a)), 2))
    stop = end + 1
    segment = a[start:stop]
    used = set(segment)

    rest = tuple(x for x in b[stop:] + b[:stop] if x not in used)

    split = len(a) - stop
    return rest[split:] + segment + rest[:split]

def mutate(tour, rng):
    start, end = sorted(rng.sample(range(len(tour)), 2))
    stop = end + 1
    return tour[:start] + tour[start:stop][::-1] + tour[stop:]

~~~

## 实验二 · 变异独立生成

[请求记录](../results/exp2/formal-32768/default/mutate/1/Independent/05.json)

~~~text
为对称 TSP 设计一个不同于基线的 mutate 函数。先简述机制及退化情况，再给一个 python 代码块。
与下方函数签名一致。只使用 Python 内置容器和传入的 rng，禁止导入、外部状态、IO、局部搜索。
路线为 0 到 n-1 的排列元组，旋转反向等价，编号无几何意义，输出元组必须覆盖每个城市恰好一次。
种群16，二元锦标赛，单精英，交叉率0.9，变异率0.2，9599代。目标为降低最终路线长度。
另一算子固定为基线。基线代码：
def crossover(a, b, rng):
    start, end = sorted(rng.sample(range(len(a)), 2))
    stop = end + 1
    segment = a[start:stop]
    used = set(segment)

    rest = tuple(x for x in b[stop:] + b[:stop] if x not in used)

    split = len(a) - stop
    return rest[split:] + segment + rest[:split]

def mutate(tour, rng):
    start, end = sorted(rng.sample(range(len(tour)), 2))
    stop = end + 1
    return tour[:start] + tour[start:stop][::-1] + tour[stop:]

~~~

## 实验二 · 交叉改写

[请求记录](../results/exp2/formal-32768/default/crossover/1/Evolved/05.json)

~~~text
为对称 TSP 设计一个不同于基线的 crossover 函数。先简述机制及退化情况，再给一个 python 代码块。
与下方函数签名一致。只使用 Python 内置容器和传入的 rng，禁止导入、外部状态、IO、局部搜索。
路线为 0 到 n-1 的排列元组，旋转反向等价，编号无几何意义，输出元组必须覆盖每个城市恰好一次。
种群16，二元锦标赛，单精英，交叉率0.9，变异率0.2，9599代。目标为降低最终路线长度。
另一算子固定为基线。基线代码：
def crossover(a, b, rng):
    start, end = sorted(rng.sample(range(len(a)), 2))
    stop = end + 1
    segment = a[start:stop]
    used = set(segment)

    rest = tuple(x for x in b[stop:] + b[:stop] if x not in used)

    split = len(a) - stop
    return rest[split:] + segment + rest[:split]

def mutate(tour, rng):
    start, end = sorted(rng.sample(range(len(tour)), 2))
    stop = end + 1
    return tour[:start] + tour[start:stop][::-1] + tour[stop:]

改写此父本
def crossover(a, b, rng):
    n = len(a)
    if n < 3:
        return tuple(a)

    # 合并两个父代环的无向邻接关系，公共边去重
    adj = [set() for _ in range(n)]
    for tour in (a, b):
        for i in range(n):
            u = tour[i]
            v = tour[(i + 1) % n]
            if u != v:
                adj[u].add(v)
                adj[v].add(u)

    # 优先从当前度数最小的城市中随机选起点
    min_deg = min(len(adj[c]) for c in range(n))
    start_pool = [c for c in range(n) if len(adj[c]) == min_deg]
    start = start_pool[rng.randrange(len(start_pool))]

    # unused 支持 O(1) 随机取未用城市；pos[c] == -1 表示已用
    unused = list(range(n))
    pos = list(range(n))

    idx = pos[start]
    last = unused[-1]
    unused[idx] = last
    pos[last] = idx
    unused.pop()
    pos[start] = -1

    result = [start]

    # 起点已使用，从所有邻接表中删除它
    for v in list(adj[start]):
        adj[v].discard(start)

    while len(result) < n:
        current = result[-1]
        cand = [v for v in adj[current] if pos[v] != -1]

        if cand:
            best_deg = min(len(adj[v]) for v in cand)
            choices = [v for v in cand if len(adj[v]) == best_deg]
            nxt = choices[rng.randrange(len(choices))]
        else:
            # 当前分量提前封闭，随机跳到任一未使用城市
            nxt = unused[rng.randrange(len(unused))]

        result.append(nxt)

        idx = pos[nxt]
        last = unused[-1]
        unused[idx] = last
        pos[last] = idx
        unused.pop()
        pos[nxt] = -1

        # 已使用的 nxt 从所有邻接表中删除
        for v in list(adj[nxt]):
            adj[v].discard(nxt)

    return tuple(result)

设计集各实例 Gap%、相对人工差值及秒数：{"eil51": [5.046948356807512, -0.46948356807512504, 5.142241428500711], "kroA100": [28.723804153744947, -7.386523822948963, 7.369476613499501], "pr107": [30.29140238810013, -4.145317472857364, 5.985872266000115], "st70": [16.666666666666664, 7.259259259259256, 5.485621402000106]}
~~~

## 实验二 · 交叉融合

[请求记录](../results/exp2/formal-32768/default/crossover/1/Evolved/07.json)

~~~text
为对称 TSP 设计一个不同于基线的 crossover 函数。先简述机制及退化情况，再给一个 python 代码块。
与下方函数签名一致。只使用 Python 内置容器和传入的 rng，禁止导入、外部状态、IO、局部搜索。
路线为 0 到 n-1 的排列元组，旋转反向等价，编号无几何意义，输出元组必须覆盖每个城市恰好一次。
种群16，二元锦标赛，单精英，交叉率0.9，变异率0.2，9599代。目标为降低最终路线长度。
另一算子固定为基线。基线代码：
def crossover(a, b, rng):
    start, end = sorted(rng.sample(range(len(a)), 2))
    stop = end + 1
    segment = a[start:stop]
    used = set(segment)

    rest = tuple(x for x in b[stop:] + b[:stop] if x not in used)

    split = len(a) - stop
    return rest[split:] + segment + rest[:split]

def mutate(tour, rng):
    start, end = sorted(rng.sample(range(len(tour)), 2))
    stop = end + 1
    return tour[:start] + tour[start:stop][::-1] + tour[stop:]

融合两个父本的思路
def crossover(a, b, rng):
    n = len(a)
    if n < 3:
        return tuple(a)

    # 合并两个父代环的无向邻接关系，公共边去重
    adj = [set() for _ in range(n)]
    for tour in (a, b):
        for i in range(n):
            u = tour[i]
            v = tour[(i + 1) % n]
            if u != v:
                adj[u].add(v)
                adj[v].add(u)

    # 优先从当前度数最小的城市中随机选起点
    min_deg = min(len(adj[c]) for c in range(n))
    start_pool = [c for c in range(n) if len(adj[c]) == min_deg]
    start = start_pool[rng.randrange(len(start_pool))]

    # unused 支持 O(1) 随机取未用城市；pos[c] == -1 表示已用
    unused = list(range(n))
    pos = list(range(n))

    idx = pos[start]
    last = unused[-1]
    unused[idx] = last
    pos[last] = idx
    unused.pop()
    pos[start] = -1

    result = [start]

    # 起点已使用，从所有邻接表中删除它
    for v in list(adj[start]):
        adj[v].discard(start)

    while len(result) < n:
        current = result[-1]
        cand = [v for v in adj[current] if pos[v] != -1]

        if cand:
            best_deg = min(len(adj[v]) for v in cand)
            choices = [v for v in cand if len(adj[v]) == best_deg]
            nxt = choices[rng.randrange(len(choices))]
        else:
            # 当前分量提前封闭，随机跳到任一未使用城市
            nxt = unused[rng.randrange(len(unused))]

        result.append(nxt)

        idx = pos[nxt]
        last = unused[-1]
        unused[idx] = last
        pos[last] = idx
        unused.pop()
        pos[nxt] = -1

        # 已使用的 nxt 从所有邻接表中删除
        for v in list(adj[nxt]):
            adj[v].discard(nxt)

    return tuple(result)

设计集各实例 Gap%、相对人工差值及秒数：{"eil51": [5.046948356807512, -0.46948356807512504, 5.142241428500711], "kroA100": [28.723804153744947, -7.386523822948963, 7.369476613499501], "pr107": [30.29140238810013, -4.145317472857364, 5.985872266000115], "st70": [16.666666666666664, 7.259259259259256, 5.485621402000106]}
def crossover(a, b, rng):
    n = len(a)
    if n <= 3:
        return tuple(a)

    # 无向邻接表：值为该无向边在两个父代中出现的次数
    adj = [dict() for _ in range(n)]
    for parent in (a, b):
        for i in range(n):
            u = parent[i]
            v = parent[(i + 1) % n]
            if u == v:
                continue
            adj[u][v] = adj[u].get(v, 0) + 1
            adj[v][u] = adj[v].get(u, 0) + 1

    start = rng.randrange(n)
    visited = [False] * n
    visited[start] = True
    child = [start]
    cur = start

    for _ in range(n - 1):
        # 先找出现次数最多的未访问邻边（公共边优先）
        cand = []
        best_count = -1
        for v, cnt in adj[cur].items():
            if not visited[v]:
                if cnt > best_count:
                    best_count = cnt
                    cand = [v]
                elif cnt == best_count:
                    cand.append(v)

        if not cand:
            # 断路：随机跳到任一未访问城市
            unvisited = [city for city in range(n) if not visited[city]]
            nxt = unvisited[rng.randrange(len(unvisited))]
        else:
            # 并列候选中选择剩余未访问邻接度最小者，避免孤立城市
            min_deg = None
            tied = []
            for v in cand:
                deg = 0
                for w in adj[v]:
                    if not visited[w]:
                        deg += 1
                if min_deg is None or deg < min_deg:
                    min_deg = deg
                    tied = [v]
                elif deg == min_deg:
                    tied.append(v)
            nxt = tied[rng.randrange(len(tied))]

        visited[nxt] = True
        child.append(nxt)
        cur = nxt

    return tuple(child)

设计集各实例 Gap%、相对人工差值及秒数：{"eil51": [11.3849765258216, 5.868544600938963, 2.3146288010002536], "kroA100": [32.95273000657832, -3.1575979701155887, 4.576352000000043], "pr107": [33.17382570029117, -1.2628941606663275, 4.683690199500234], "st70": [8.81481481481481, -0.5925925925925988, 3.1652072445003796]}
~~~

## 实验二 · 变异改写

[请求记录](../results/exp2/formal-32768/default/mutate/3/Evolved/13.json)

~~~text
为对称 TSP 设计一个不同于基线的 mutate 函数。先简述机制及退化情况，再给一个 python 代码块。
与下方函数签名一致。只使用 Python 内置容器和传入的 rng，禁止导入、外部状态、IO、局部搜索。
路线为 0 到 n-1 的排列元组，旋转反向等价，编号无几何意义，输出元组必须覆盖每个城市恰好一次。
种群16，二元锦标赛，单精英，交叉率0.9，变异率0.2，9599代。目标为降低最终路线长度。
另一算子固定为基线。基线代码：
def crossover(a, b, rng):
    start, end = sorted(rng.sample(range(len(a)), 2))
    stop = end + 1
    segment = a[start:stop]
    used = set(segment)

    rest = tuple(x for x in b[stop:] + b[:stop] if x not in used)

    split = len(a) - stop
    return rest[split:] + segment + rest[:split]

def mutate(tour, rng):
    start, end = sorted(rng.sample(range(len(tour)), 2))
    stop = end + 1
    return tour[:start] + tour[start:stop][::-1] + tour[stop:]

改写此父本
def mutate(tour, rng):
    n = len(tour)
    if n <= 3:
        return tour

    anchor = tour[0]
    reverse_tour = (anchor,) + tour[:0:-1]

    # 退化回退：交换位置 1 和 2，保持排列合法且不同于原路线
    fallback = (tour[0], tour[2], tour[1]) + tour[3:]

    for _ in range(6):
        # 30%：四段定向双桥；70%：偏向 2-opt 的 3-opt 变体
        if rng.randrange(10) < 3:
            p0, p1, p2, p3 = sorted(rng.sample(range(n), 4))

            a = tour[p0:p1]
            b = tour[p1:p2]
            c = tour[p2:p3]
            d = tour[p3:] + tour[:p0]

            # A-B-C-D -> A-D-C-B，保留各段方向，改变四个边界邻接
            seq = a + d + c + b
        else:
            i, j, k = sorted(rng.sample(range(n), 3))

            a = tour[i:j]
            b = tour[j:k]
            c = tour[k:] + tour[:i]

            mode = rng.randrange(9)

            # 4/9：单段翻转，对应对称 TSP 的 2-opt 型扰动
            if mode < 2:
                seq = a + b[::-1] + c
            elif mode < 4:
                seq = a + b + c[::-1]

            # 5/9：块交换或交换加单/双翻转，提供 3-opt 型结构变化
            elif mode == 4:
                seq = a + c + b
            elif mode == 5:
                seq = a + c[::-1] + b
            elif mode == 6:
                seq = a + c + b[::-1]
            elif mode == 7:
                seq = a + c[::-1] + b[::-1]
            else:
                seq = a + b[::-1] + c[::-1]

        # 回转，使原首城市仍在首位；纯旋转等价将通过此步变成同一序列
        pos = seq.index(anchor)
        candidate = seq[pos:] + seq[:pos]

        # 排除无变化及整体反向等价
        if candidate != tour and candidate != reverse_tour:
            return candidate

    return fallback

设计集各实例 Gap%、相对人工差值及秒数：{"eil51": [10.446009389671362, 4.929577464788725, 0.7510181355000896], "kroA100": [64.12696175171507, 28.016633775021162, 1.1930369100000462], "pr107": [45.466446967473985, 11.02972710651649, 1.2372332775003088], "st70": [18.96296296296296, 9.55555555555555, 0.9691004889991746]}
~~~

## 实验二 · 变异融合

[请求记录](../results/exp2/formal-32768/default/mutate/3/Evolved/15.json)

~~~text
为对称 TSP 设计一个不同于基线的 mutate 函数。先简述机制及退化情况，再给一个 python 代码块。
与下方函数签名一致。只使用 Python 内置容器和传入的 rng，禁止导入、外部状态、IO、局部搜索。
路线为 0 到 n-1 的排列元组，旋转反向等价，编号无几何意义，输出元组必须覆盖每个城市恰好一次。
种群16，二元锦标赛，单精英，交叉率0.9，变异率0.2，9599代。目标为降低最终路线长度。
另一算子固定为基线。基线代码：
def crossover(a, b, rng):
    start, end = sorted(rng.sample(range(len(a)), 2))
    stop = end + 1
    segment = a[start:stop]
    used = set(segment)

    rest = tuple(x for x in b[stop:] + b[:stop] if x not in used)

    split = len(a) - stop
    return rest[split:] + segment + rest[:split]

def mutate(tour, rng):
    start, end = sorted(rng.sample(range(len(tour)), 2))
    stop = end + 1
    return tour[:start] + tour[start:stop][::-1] + tour[stop:]

融合两个父本的思路
def mutate(tour, rng):
    n = len(tour)
    if n <= 3:
        return tour

    anchor = tour[0]
    reverse_tour = (anchor,) + tour[:0:-1]

    # 退化回退：交换位置 1 和 2，保持排列合法且不同于原路线
    fallback = (tour[0], tour[2], tour[1]) + tour[3:]

    for _ in range(6):
        # 30%：四段定向双桥；70%：偏向 2-opt 的 3-opt 变体
        if rng.randrange(10) < 3:
            p0, p1, p2, p3 = sorted(rng.sample(range(n), 4))

            a = tour[p0:p1]
            b = tour[p1:p2]
            c = tour[p2:p3]
            d = tour[p3:] + tour[:p0]

            # A-B-C-D -> A-D-C-B，保留各段方向，改变四个边界邻接
            seq = a + d + c + b
        else:
            i, j, k = sorted(rng.sample(range(n), 3))

            a = tour[i:j]
            b = tour[j:k]
            c = tour[k:] + tour[:i]

            mode = rng.randrange(9)

            # 4/9：单段翻转，对应对称 TSP 的 2-opt 型扰动
            if mode < 2:
                seq = a + b[::-1] + c
            elif mode < 4:
                seq = a + b + c[::-1]

            # 5/9：块交换或交换加单/双翻转，提供 3-opt 型结构变化
            elif mode == 4:
                seq = a + c + b
            elif mode == 5:
                seq = a + c[::-1] + b
            elif mode == 6:
                seq = a + c + b[::-1]
            elif mode == 7:
                seq = a + c[::-1] + b[::-1]
            else:
                seq = a + b[::-1] + c[::-1]

        # 回转，使原首城市仍在首位；纯旋转等价将通过此步变成同一序列
        pos = seq.index(anchor)
        candidate = seq[pos:] + seq[:pos]

        # 排除无变化及整体反向等价
        if candidate != tour and candidate != reverse_tour:
            return candidate

    return fallback

设计集各实例 Gap%、相对人工差值及秒数：{"eil51": [10.446009389671362, 4.929577464788725, 0.7510181355000896], "kroA100": [64.12696175171507, 28.016633775021162, 1.1930369100000462], "pr107": [45.466446967473985, 11.02972710651649, 1.2372332775003088], "st70": [18.96296296296296, 9.55555555555555, 0.9691004889991746]}
def mutate(tour, rng):
    n = len(tour)
    if n <= 3:
        return tour

    anchor = tour[0]
    reverse_tour = (anchor,) + tour[:0:-1]

    for _ in range(4):
        i, j, k = sorted(rng.sample(range(n), 3))

        # 三个非空环状块，保持各自当前方向
        a = tour[i:j]
        b = tour[j:k]
        c = tour[k:] + tour[:i]

        mode = rng.randrange(7)
        if mode == 0:
            seq = a + c + b
        elif mode == 1:
            seq = a + c[::-1] + b
        elif mode == 2:
            seq = a + c + b[::-1]
        elif mode == 3:
            seq = a + c[::-1] + b[::-1]
        elif mode == 4:
            seq = a + b[::-1] + c
        elif mode == 5:
            seq = a + b + c[::-1]
        else:
            seq = a + b[::-1] + c[::-1]

        # 回转到父本首城市，避免产生纯旋转等价
        p = seq.index(anchor)
        candidate = seq[p:] + seq[:p]

        # 排除无变化以及整体反向等价
        if candidate != tour and candidate != reverse_tour:
            return candidate

    # 小规模或连续退化时的确定性回退：交换相邻两个城市
    return (tour[0], tour[2], tour[1]) + tour[3:]

设计集各实例 Gap%、相对人工差值及秒数：{"eil51": [8.450704225352112, 2.934272300469475, 1.2903350185006275], "kroA100": [61.50032891645522, 25.390000939761308, 1.8372590434992162], "pr107": [52.03710809651717, 17.600388235559677, 1.947386561500025], "st70": [19.111111111111114, 9.703703703703706, 1.6419296405010755]}
~~~
