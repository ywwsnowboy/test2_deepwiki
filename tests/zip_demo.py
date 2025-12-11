# 模拟三个列表，分别代表：子进程连接、父进程连接、环境函数
child_conns = ["Child_Conn_0", "Child_Conn_1", "Child_Conn_2"]
parent_conns = ["Parent_Conn_0", "Parent_Conn_1", "Parent_Conn_2"]
env_fns = ["Env_Function_A", "Env_Function_B", "Env_Function_C"]

print("--- 1. 基本用法：将三个列表打包 ---")
zipped = zip(child_conns, parent_conns, env_fns)
# zip 返回的是一个迭代器，我们可以把它转成列表来看结果
print(list(zipped))
# 输出结果形如：
# [
#   ('Child_Conn_0', 'Parent_Conn_0', 'Env_Function_A'), 
#   ('Child_Conn_1', 'Parent_Conn_1', 'Env_Function_B'), 
#   ('Child_Conn_2', 'Parent_Conn_2', 'Env_Function_C')
# ]


print("\n--- 2. 在 for 循环中使用（代码中的用法） ---")
# 这就是 env_wrappers.py 中的用法：
# for (child_conn, parent_conn, env_fn) in zip(...):
for i, (child, parent, func) in enumerate(zip(child_conns, parent_conns, env_fns)):
    print(f"第 {i} 组数据:")
    print(f"  子进程端: {child}")
    print(f"  父进程端: {parent}")
    print(f"  环境函数: {func}")
    # 在实际代码中，这里就是 Process(target=worker, args=(child, parent, func))


print("\n--- 3. 列表长度不一致的情况 ---")
list_short = [1, 2]
list_long = ['a', 'b', 'c', 'd']
# zip 会以最短的那个列表为准，多出来的会被丢弃
print(f"Short zip: {list(zip(list_short, list_long))}")
