"""Gradio 前端界面"""
import gradio as gr
import requests
import json

API_URL = "http://127.0.0.1:8000"

def upload_documents(files):
    """上传文档并索引"""
    if not files:
        return "请选择文件"
    
    try:
        url = f"{API_URL}/api/index/upload"
        files_data = [("files", (f.name, open(f.name, "rb"))) for f in files]
        response = requests.post(url, files=files_data)
        
        if response.status_code == 200:
            result = response.json()
            return f"✅ 成功索引 {len(result['doc_ids'])} 个文档"
        else:
            return f"❌ 上传失败: {response.text}"
    except Exception as e:
        return f"❌ 错误: {str(e)}"

def query_knowledge(question):
    """查询知识库"""
    if not question.strip():
        return "", [], ""
    
    try:
        url = f"{API_URL}/api/query"
        payload = {"query": question}
        response = requests.post(url, json=payload)
        
        if response.status_code == 200:
            result = response.json()
            answer = result.get("answer", "暂无回答")
            sources = result.get("sources", [])
            contexts = result.get("contexts", [])
            
            context_texts = []
            for ctx in contexts[:3]:
                content = ctx.get("content", "")[:300] + "..." if len(ctx.get("content", "")) > 300 else ctx.get("content", "")
                source = ctx.get("source", "未知来源")
                context_texts.append(f"**来源**: {source}\n\n{content}")
            
            return answer, sources, "\n\n---\n\n".join(context_texts) if context_texts else ""
        else:
            return f"查询失败: {response.text}", [], ""
    except Exception as e:
        return f"错误: {str(e)}", [], ""

def list_documents():
    """列出已索引文档"""
    try:
        url = f"{API_URL}/api/index/list"
        response = requests.get(url)
        
        if response.status_code == 200:
            result = response.json()
            docs = result.get("documents", [])
            if docs:
                return "\n\n".join([f"- {doc.get('source', '')} (ID: {doc.get('doc_id', '')[:8]}...)" for doc in docs])
            else:
                return "暂无已索引的文档"
        else:
            return f"获取失败: {response.text}"
    except Exception as e:
        return f"错误: {str(e)}"

with gr.Blocks(title="RAG Knowledge Manager", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 📚 RAG 知识管理系统
        
        基于 Qwen3.5 的多模态问答系统，支持 PDF、Markdown、图片等知识源。
        """
    )
    
    with gr.Tab("问答"):
        with gr.Row():
            with gr.Column(scale=1):
                question = gr.Textbox(
                    label="输入你的问题",
                    placeholder="请输入你想查询的问题...",
                    lines=3,
                    container=True
                )
                submit_btn = gr.Button("🔍 查询", variant="primary", size="lg")
            
            with gr.Column(scale=2):
                answer = gr.Markdown(
                    label="回答",
                    value="回答将显示在这里..."
                )
        
        with gr.Accordion("📖 参考资料", open=False):
            sources = gr.List(label="来源")
            contexts = gr.Markdown(label="相关上下文")
        
        submit_btn.click(
            fn=query_knowledge,
            inputs=[question],
            outputs=[answer, sources, contexts]
        )
        question.submit(
            fn=query_knowledge,
            inputs=[question],
            outputs=[answer, sources, contexts]
        )
    
    with gr.Tab("文档管理"):
        with gr.Row():
            files = gr.File(
                label="选择文档",
                file_types=[".pdf", ".md", ".txt", ".png", ".jpg", ".jpeg"],
                file_count="multiple"
            )
            upload_btn = gr.Button("⬆️ 上传并索引", variant="secondary", size="lg")
        
        upload_status = gr.Textbox(label="上传状态", interactive=False)
        
        upload_btn.click(
            fn=upload_documents,
            inputs=[files],
            outputs=[upload_status]
        )
        
        gr.Markdown("---")
        
        list_btn = gr.Button("📋 列出已索引文档")
        doc_list = gr.Markdown(label="已索引文档")
        
        list_btn.click(
            fn=list_documents,
            inputs=[],
            outputs=[doc_list]
        )
    
    with gr.Tab("关于"):
        gr.Markdown(
            """
            ## 系统特性
            
            - **多模态支持**: PDF、Markdown、图片(OCR+VLM)
            - **多路召回**: BM25 + 向量检索
            - **智能重排**: BGE Rerank 精排
            - **查询改写**: HyDE 假设性回答增强
            - **增量索引**: 基于文档 Hash 的热更新
            - **分层缓存**: LLM 响应与索引结构复用
            
            ## 技术栈
            
            - **LLM**: Ollama Qwen3.5:9b
            - **向量库**: Chroma
            - **框架**: LangChain + FastAPI + Gradio
            
            ## API 地址
            
            - API: http://127.0.0.1:8000
            - 文档: http://127.0.0.1:8000/docs
            """
        )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
