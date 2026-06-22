[README.md](https://github.com/user-attachments/files/29198296/README.md)
# 📚 RAG Knowledge Manager

基于 Qwen3.5 的多模态 RAG（Retrieval-Augmented Generation）问答系统，支持 PDF、Markdown、图片等知识源，提供高效的文档索引、智能问答和知识检索能力。

## ✨ 功能特性

### 🎯 核心功能
- **多模态文档解析**：支持 PDF、Markdown、图片（OCR+VLM）等多种格式
- **智能问答**：基于检索增强生成，回答精准且可溯源
- **多路召回**：BM25 + 向量检索的混合检索策略
- **查询改写**：HyDE 假设性回答增强检索效果
- **Rerank 精排**：基于文本相似度的结果重排序

### 🔧 工程优化
- **增量索引**：基于文档 Hash 的热更新机制，支持新增、修改、删除的快速同步
- **分层缓存**：LLM 响应缓存与索引结构复用，提升响应效率
- **工厂模式**：解析器、向量化器、检索器等组件可插拔，便于效果对比
- **低置信度二次检索**：自动检测回答置信度，低置信时触发二次检索

### 📊 测评体系
- **RAGAS 测评**：Faithfulness、Answer Relevancy、Context Precision 等指标
- **检索指标**：MRR@K、Hit@K、NDCG 等量化分析

## 🛠️ 技术栈

| 模块 | 技术 | 说明 |
|------|------|------|
| **LLM** | Ollama Qwen3.5:9b | 本地部署的大语言模型 |
| **向量库** | Chroma | 轻量级向量数据库 |
| **嵌入模型** | all-MiniLM-L6-v2 | 轻量级文本嵌入 |
| **框架** | LangChain + FastAPI + Gradio | 全链路开发框架 |
| **OCR** | RapidOCR | 图片文字识别 |
| **测评** | RAGAS | RAG 系统评估框架 |

## 📁 项目结构

```
Rag/
├── app/                    # 应用核心代码
│   ├── api/               # FastAPI 接口层
│   │   └── main.py        # API 主入口
│   ├── core/              # 核心公共组件
│   │   ├── config.py      # 配置管理
│   │   ├── factory.py     # 工厂模式（可插拔组件）
│   │   ├── cache.py       # 分层缓存
│   │   └── incremental.py # 增量索引
│   ├── index/             # 离线索引 pipeline
│   │   ├── parser/        # 文档解析器（PDF/MD/图片）
│   │   ├── chunker/       # 分块策略
│   │   └── indexer/       # 索引构建（BM25 + Chroma）
│   ├── retrieval/         # 在线检索 pipeline
│   │   ├── rewrite/       # 查询改写
│   │   ├── route/         # 问题路由
│   │   ├── recall/        # 多路召回
│   │   ├── rerank/        # Rerank 精排
│   │   └── generate/      # 回答生成
│   └── eval/              # 测评模块
├── data/                  # 数据目录
│   ├── documents/         # 原始文档存储
│   └── index/             # 索引存储
├── config.yaml            # 配置文件
├── requirements.txt       # 依赖清单
├── main.py                # 后端服务入口
├── frontend.py            # 前端界面入口
└── README.md              # 项目说明
```

## 🚀 快速开始

### 环境要求
- Python >= 3.10
- Ollama >= 0.3.0
- CUDA 11.8+（推荐，用于 GPU 加速）

### 安装步骤

1. **克隆项目**
```bash
git clone https://github.com/godyixiansheng/rag-knowledge-manager.git
cd rag-knowledge-manager
```

2. **安装依赖**
```bash
pip install -r requirements.txt
```

3. **安装 Ollama**
```bash
# Windows
winget install Ollama.Ollama

# 拉取 Qwen3.5 模型
ollama pull qwen3.5:9b
```

### 启动服务

1. **启动后端 API**
```bash
python main.py
```

2. **启动前端界面**（新开终端）
```bash
python frontend.py
```

3. **访问服务**
- API 文档：http://127.0.0.1:8000/docs
- 前端界面：http://127.0.0.1:7860

## 📖 使用指南

### 1. 上传文档
1. 打开前端界面：http://127.0.0.1:7860
2. 切换到「文档管理」标签页
3. 点击「选择文档」，选择 PDF/Markdown/图片文件
4. 点击「上传并索引」

### 2. 智能问答
1. 切换到「问答」标签页
2. 在输入框中输入问题
3. 点击「查询」或按 Enter 键
4. 查看回答和参考资料

### 3. API 调用

```bash
# 上传文档
curl -X POST "http://127.0.0.1:8000/api/index/upload" \
  -F "files=@your_document.pdf"

# 提问
curl -X POST "http://127.0.0.1:8000/api/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "你的问题"}'

# 列出已索引文档
curl "http://127.0.0.1:8000/api/index/list"
```

## ⚙️ 配置说明

```yaml
# config.yaml 主要配置项

# Ollama 配置
ollama:
  base_url: "http://localhost:11434"
  model: "qwen3.5:9b"

# 索引配置
index:
  chunk_size: 512        # 分块大小
  chunk_overlap: 128     # 重叠大小

# 检索配置
retrieval:
  top_k: 5               # 召回数量
  rerank_top_k: 3        # 重排后数量
  confidence_threshold: 0.5  # 低置信度阈值
```

## 🧪 测评

```python
from app.eval import EvaluationRunner

# 准备测试数据
test_data = [
    {
        "question": "问题1",
        "answer": "回答1",
        "contexts": [...],
        "ground_truth": "真实答案1",
        "predictions": [...],
        "labels": [...]
    }
]

# 执行测评
evaluator = EvaluationRunner()
results = evaluator.run_full_evaluation(test_data)
print(results)
```

## 📝 贡献指南

欢迎提交 Issue 和 Pull Request！

### 开发规范
- 使用 Python 3.10+ 语法
- 遵循 PEP 8 代码规范
- 添加必要的注释和文档
- 编写单元测试

## 📄 许可证

MIT License

## 🙏 致谢

- [LangChain](https://www.langchain.com/) - RAG 框架
- [Ollama](https://ollama.com/) - LLM 本地部署
- [Chroma](https://www.trychroma.com/) - 向量数据库
- [Gradio](https://www.gradio.app/) - 前端界面

---

**项目地址**: [https://github.com/godyixiansheng/rag-knowledge-manager](https://github.com/godyixiansheng/rag-knowledge-manager)
