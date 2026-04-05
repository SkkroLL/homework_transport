import numpy as np

def transport_simplex(supply, demand, cost):
    """
    
    Решение транспортной задачи методом потенциалов.
    начальный опорный план строится методом минимального элемента
    
    """
    supply = np.array(supply, dtype=float)
    demand = np.array(demand, dtype=float)
    cost = np.array(cost, dtype=float)
    m, n = cost.shape

    # Проверка закрытости модели
    if abs(sum(supply) - sum(demand)) > 1e-6:
        raise ValueError("Задача не закрыта! Сумма запасов != сумме потребностей")

    # ---------- 1 Начальный опорный план (метод минимального элемента)  ----------

    supply_left = supply.copy()
    demand_left = demand.copy()
    plan = np.zeros((m, n), dtype=float)

    while np.any(supply_left > 0) and np.any(demand_left > 0):
        min_cost = np.inf
        i_min, j_min = -1, -1
        for i in range(m):
            for j in range(n):
                if supply_left[i] > 0 and demand_left[j] > 0 and cost[i, j] < min_cost:
                    min_cost = cost[i, j]
                    i_min, j_min = i, j
        x = min(supply_left[i_min], demand_left[j_min])
        plan[i_min, j_min] = x
        supply_left[i_min] -= x
        demand_left[j_min] -= x

    # ---------- 2 Метод потенциалов  -------------
    while True:
        basic = list(zip(*np.where(plan > 0)))
        if len(basic) != m + n - 1:
            pass

        u = np.full(m, np.nan)
        v = np.full(n, np.nan)
        u[0] = 0 
        changed = True
        while changed:
            changed = False
            for i, j in basic:
                if not np.isnan(u[i]) and np.isnan(v[j]):
                    v[j] = cost[i, j] - u[i]
                    changed = True
                elif not np.isnan(v[j]) and np.isnan(u[i]):
                    u[i] = cost[i, j] - v[j]
                    changed = True

        delta = np.zeros((m, n))
        for i in range(m):
            for j in range(n):
                if plan[i, j] == 0: 
                    delta[i, j] = cost[i, j] - (u[i] + v[j])

        if np.all(delta >= -1e-6):
            break
        i0, j0 = np.unravel_index(np.argmin(delta), delta.shape)

        cycle = []
        stack = [(i0, j0, 0, None)] 
        visited = set()
        path = []
        found = False

        def dfs(i, j, step):
            nonlocal found
            if found:
                return
            if step > 0 and i == i0 and j == j0:
                path.append((i, j))
                found = True
                return
            if (i, j) in visited:
                return
            visited.add((i, j))
            if step > 0 and step % 2 == 1: 
                for col in range(n):
                    if col != j and plan[i, col] > 0:
                        path.append((i, col))
                        dfs(i, col, step + 1)
                        if found:
                            return
                        path.pop()
            else:
                for row in range(m):
                    if row != i and plan[row, j] > 0:
                        path.append((row, j))
                        dfs(row, j, step + 1)
                        if found:
                            return
                        path.pop()
            visited.remove((i, j))

        path = [(i0, j0)]
        dfs(i0, j0, 0)
        if path[-1] == (i0, j0) and len(path) > 1:
            path = path[:-1]
        cycle = path

        min_val = np.inf
        for idx, (i, j) in enumerate(cycle):
            if idx % 2 == 1: 
                if plan[i, j] < min_val:
                    min_val = plan[i, j]

        for idx, (i, j) in enumerate(cycle):
            if idx % 2 == 0:
                plan[i, j] += min_val
            else:
                plan[i, j] -= min_val

        plan[np.abs(plan) < 1e-8] = 0

    return plan, np.sum(plan * cost)


# -----------------------------------------------------------------------------------------
# варианта 3
supply = [80, 70, 50]
demand = [45, 55, 100]
cost = [
    [6, 4, 3],
    [1, 5, 2],
    [3, 1, 5]
]

plan, total_cost = transport_simplex(supply, demand, cost)

print("Оптимальный план перевозок:")
print(plan.astype(int))
print(f"Минимальная стоимость: {total_cost:.0f}")