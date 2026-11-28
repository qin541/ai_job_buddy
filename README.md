# AI 求职搭子

一个基于 Streamlit 的简历 × JD 匹配分析应用。上传一次 PDF 简历，粘贴岗位 JD，即可得到：

- 应届生 / 社招赛道判断
- 综合、经验、技能三个 ECharts 渐变圆环评分
- 简历优势、能力欠缺、修改建议三张毛玻璃分析卡
- 招聘平台 URL 拦截与网络/API 异常友好提示

## 运行

在 PowerShell 中执行：

```powershell
cd C:\Users\Lenovo\ai_job_buddy
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

浏览器会自动打开 `http://localhost:8501`。如果没有自动打开，手动访问该地址。

## 配置模型

启动后有两种方式配置：

1. 直接在左侧「模型连接」中填写 API Key（推荐，密钥只保存在当前 Streamlit 会话中）。
2. 启动前设置环境变量：

```powershell
$env:DEEPSEEK_API_KEY="sk-你的密钥"
$env:DEEPSEEK_BASE_URL="https://api.deepseek.com"
$env:DEEPSEEK_MODEL="deepseek-chat"
streamlit run app.py
```

默认适配 DeepSeek 的 OpenAI 兼容接口，也可以在「高级连接设置」中换成其他兼容 `openai` SDK 的服务。

## 使用

1. 在左侧上传文本型 PDF 简历（不超过 10MB）。解析成功后再次操作不会要求重复上传。
2. 在底部输入框粘贴岗位 JD 纯文本，按 Enter 发送。
3. 如果粘贴的是 `http://` 或 `https://` 开头的链接，应用会直接提示手动复制 JD，而不会尝试抓取网页。

## 文件

- `app.py`：完整应用
- `requirements.txt`：依赖
