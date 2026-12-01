# 运筹学课程RAG与确定性核验导学系统

本仓库用于系统设计与技术验证复现，提供32张课程知识卡、BM25/E5混合检索、术语扩展、RRF、MMR、受支持题型的确定性计算和真实前端。未报告专家双盲语义评分、Cohen κ、总体概念正确率或学习增益。不是经验证优于通用大模型的新模型。

## 安装与运行（Python 3.11/3.12）
```bash
git clone https://github.com/Hanlin308/or-rag-tutor-reproducibility.git
cd or-rag-tutor-reproducibility
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_models.py
```
完整参考模型约5.2 GB，需另安装官方llama.cpp的`llama-server`（保留其依赖库）。只查课程、运行数值工具时可先用`--embedding-only`下载约0.49 GB编码器；缺少生成服务时会明确显示检索原文。

在第一个终端启动模型，Qwen两个分片必须放在同一目录：
```bash
llama-server -m models/qwen/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf --host 127.0.0.1 --port 8767 --ctx-size 4096 -ngl 0
```
第二个终端激活同一虚拟环境后：
```bash
python run.py
```
打开 http://127.0.0.1:8891 ，接口文档位于 `/docs`。CPU推理较慢，可按llama.cpp官方说明调整GPU卸载；未做课堂并发测试。已有E5资产可通过`OR_EMBEDDING_DIR`指定包含model.onnx和tokenizer.json的目录。

## 最小验证与实验重放
```bash
python scripts/verify_archive.py
python tests/test_system.py
python tests/check_numeric_archive.py
# 以下会调用本地模型，按冻结的单种子协议重放，输出另存于runtime且不覆盖历史档案：
python scripts/replay_frozen.py
```
例题：`M/M/1，λ=3人/分钟，μ=5人/分钟，求平均排队等待时间Wq`，结果为3/10分钟；随后提交`我算得18秒`。LP例题：`最大化4x+y，约束x+y≤3、x≤2、y≤2，x,y≥0，求最优解`，最优点(2,1)、值9。

## 复现边界
`evidence/final_evaluation.json`是最终240条记录；历史240条、修订F的80条与8条来源更正重跑分开保存，不能重复合并。40题均为暴露开发题，记录中的ok仅表示请求执行成功。实际失败回答保留。

网页：温度0、种子20261201、900词元。历史评价：温度0、种子11、600/1200词元。仓库参考下载锁定上游修订号和SHA256。公开ONNX与原实验本机ONNX的文件哈希不同；官方Qwen为分片文件，原实验为单文件。参考下载用于可运行复现，不保证逐字或逐位重放旧结果。严格比较原档案需核对`evidence/original_model_assets.json`中的原始资产哈希以及推理后端。原模型文件和后端二进制未擅自重发。

模型来源：[Qwen](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF)、[E5 ONNX](https://huggingface.co/Xenova/multilingual-e5-small)、[llama.cpp](https://github.com/ggml-org/llama.cpp)。模型遵循各上游许可；KaTeX的MIT许可保留。当前未为作者代码擅自指定再许可条款。

本仓库不包含作者个人资料、教师评审报告、论文原件、密码或访问令牌。公开仓库不是Zenodo归档，本发布不声称已有归档DOI。

## 实际界面

![标准布局](docs/interface_lp_overview.jpg)

![原题候选解核验](docs/interface_lp_followup.jpg)

截图来自实际运行，展示功能而非学习效果；关联卡仍可能包含非必要材料。
