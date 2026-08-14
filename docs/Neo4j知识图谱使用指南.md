# Neo4j 知识图谱使用指南

## 🚀 快速开始

### 1. 启动Neo4j

```bash
# 使用Docker启动Neo4j
docker-compose -f docker-compose.neo4j.yml up -d

# 查看日志
docker-compose -f docker-compose.neo4j.yml logs -f
```

### 2. 访问Neo4j浏览器

打开浏览器访问：http://localhost:7474

**登录信息：**
- 用户名：`neo4j`
- 密码：`agentflow123`

### 3. 安装Python依赖

```bash
pip install neo4j
```

### 4. 初始化数据

```python
from app.knowledge_graph.neo4j_manager import init_neo4j_with_sample_data

# 初始化示例数据
init_neo4j_with_sample_data()
```

---

## 📊 Neo4j浏览器使用

### 常用Cypher查询

#### 1. 查看所有节点

```cypher
MATCH (n) RETURN n LIMIT 100
```

#### 2. 查看所有专业

```cypher
MATCH (m:Major) RETURN m
```

#### 3. 查看专业及其课程

```cypher
MATCH (m:Major)-[:CONTAINS]->(c:Course)
WHERE m.name = "人工智能"
RETURN m, c
```

#### 4. 查看先修关系

```cypher
MATCH (c:Course)-[:PREREQUISITE]->(pre:Course)
RETURN c, pre
```

#### 5. 查看完整图谱

```cypher
MATCH (n)-[r]->(m)
RETURN n, r, m
LIMIT 200
```

---

## 💻 Python代码使用

### 1. 连接Neo4j

```python
from app.knowledge_graph.neo4j_manager import Neo4jManager

manager = Neo4jManager()
manager.connect(
    uri="bolt://localhost:7687",
    user="neo4j",
    password="agentflow123"
)
```

### 2. 查询专业信息

```python
# 获取专业信息
info = manager.get_major_info("人工智能")
print(info)

# 输出：
# {
#     "name": "人工智能",
#     "properties": {"required_credits": 160, "duration": 4},
#     "college": "计算机学院",
#     "courses": [
#         {"name": "数据结构", "credits": 4, "type": "required"},
#         {"name": "机器学习", "credits": 3, "type": "required"},
#         ...
#     ]
# }
```

### 3. 对比专业

```python
# 对比两个专业
comparison = manager.compare_majors("人工智能", "计算机科学与技术")
print(comparison)

# 输出：
# {
#     "major1": {"name": "人工智能", "courses": [...]},
#     "major2": {"name": "计算机科学与技术", "courses": [...]},
#     "common_courses": ["数据结构", ...],
#     "unique_to_major1": ["计算机视觉", ...],
#     "unique_to_major2": ["操作系统", ...]
# }
```

### 4. 查询课程路径

```python
# 查询从数据结构到深度学习的学习路径
paths = manager.get_course_path("数据结构", "深度学习")
print(paths)

# 输出：
# [
#     ["数据结构", "机器学习", "深度学习"],
#     ...
# ]
```

### 5. 获取图谱统计

```python
stats = manager.get_statistics()
print(stats)

# 输出：
# {
#     "node_counts": {"Major": 4, "Course": 5, "College": 3},
#     "relation_counts": {"BELONGS_TO": 4, "CONTAINS": 11, "PREREQUISITE": 4},
#     "total_nodes": 12,
#     "total_relations": 19
# }
```

---

## 🔧 配置说明

### .env配置

```bash
# Neo4j配置
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=agentflow123
```

### config/models.yaml

```yaml
knowledge_graph:
  backend: "neo4j"  # neo4j / memory
  neo4j:
    uri: "bolt://localhost:7687"
    user: "neo4j"
    password: "agentflow123"
```

---

## 📈 应用场景

### 场景1：专业介绍

```python
# 用户问：人工智能专业怎么样？
info = manager.get_major_info("人工智能")

answer = f"""
人工智能专业：
- 所属学院：{info['college']}
- 学制：{info['properties']['duration']}年
- 毕业学分：{info['properties']['required_credits']}学分
- 主要课程：{', '.join([c['name'] for c in info['courses'][:5]])}
"""
```

### 场景2：专业对比

```python
# 用户问：人工智能和计算机专业有什么区别？
comparison = manager.compare_majors("人工智能", "计算机科学与技术")

answer = f"""
相同点：
- 共同课程：{', '.join(comparison['common_courses'])}

人工智能独有：
{chr(10).join(['- ' + c for c in comparison['unique_to_major1']])}

计算机科学与技术独有：
{chr(10).join(['- ' + c for c in comparison['unique_to_major2']])}
"""
```

### 场景3：学习路径

```python
# 用户问：我想学深度学习，需要先学什么？
paths = manager.get_course_path("数据结构", "深度学习")

answer = "学习路径：\n"
for i, path in enumerate(paths, 1):
    answer += f"{i}. {' → '.join(path)}\n"
```

---

## 🛠️ 常见问题

### Q1: Neo4j连接失败

**A:** 检查：
1. Docker是否启动：`docker ps`
2. 端口是否开放：`telnet localhost 7687`
3. 密码是否正确

### Q2: 如何重置数据

**A:**
```cypher
// 清空所有数据
MATCH (n) DETACH DELETE n

// 重新初始化
from app.knowledge_graph.neo4j_manager import init_neo4j_with_sample_data
init_neo4j_with_sample_data()
```

### Q3: 如何备份数据

**A:**
```bash
# 备份
docker exec agentflow-neo4j neo4j-admin database dump neo4j --to-path=/data/backup

# 恢复
docker exec agentflow-neo4j neo4j-admin database load neo4j --from-path=/data/backup
```

---

## 📊 性能优化

### 索引创建

```cypher
// 为节点创建索引
CREATE INDEX FOR (m:Major) ON (m.name)
CREATE INDEX FOR (c:Course) ON (c.name)
CREATE INDEX FOR (col:College) ON (col.name)

// 为关系创建索引
CREATE INDEX FOR ()-[r:CONTAINS]-() ON (r)
```

### 查询优化

```cypher
// 使用PROFILE分析查询
PROFILE MATCH (m:Major)-[:CONTAINS]->(c:Course)
WHERE m.name = "人工智能"
RETURN m, c
```

---

## 🔗 相关链接

- Neo4j官方文档：https://neo4j.com/docs/
- Cypher查询语言：https://neo4j.com/docs/cypher-manual/
- Neo4j Python驱动：https://neo4j.com/docs/python-manual/current/
