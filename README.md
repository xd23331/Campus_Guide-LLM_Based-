# 校园办事指南智能问答

基于 Python、FastAPI 和本地中文向量检索的个人问答工具。
提供通知阅读、材料预览、经确认的模型问答及原文引用定位。
源码交付版本：`0.5.1-delivery.1`。本包不含真实学校资料或 API Key。

## 环境要求

- Windows 10/11，64位；本次验证为 Windows / CPython **3.12.10 x64**。
- 推荐16GB内存，至少5GB可用磁盘空间；CPU运行，不要求独立显卡。
- 首次安装依赖、下载公开模型需要网络；确认生成答案时需要访问模型服务。
- 本机 Chromium 系浏览器或 Firefox。需要可用的 Microsoft VC++ x64 运行库；
  若 PyTorch 提示 DLL 缺失，请安装微软官方 VC++ 2015–2022 Redistributable。
- 不支持直接双击 `.py` 启动，也不是无需 Python 的 EXE。

## 首次安装

先解压整个公开源码包。在该文件夹打开 PowerShell，后续命令都从这里运行。
请勿把解压目录放在学校资料包内，也不要复制他人的 `.venv`。
安装Python后可先执行 `python scripts/verify_package.py --directory .` 核对源码摘要。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip --isolated install --index-url https://pypi.org/simple pip==26.3 setuptools==84.2.1
.\.venv\Scripts\python.exe -m pip --isolated install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
.\.venv\Scripts\python.exe -m pip --isolated install --index-url https://pypi.org/simple -r requirements-embedding.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -p test_release.py -v
```

`py` 不存在时，使用已安装的 Python 3.12 对应的 `python` 替代第一行。
不需要激活虚拟环境或更改 PowerShell 执行策略。
依赖锁用于复现，不代表未来永远无漏洞；不要使用原开发目录的旧依赖范围替代本包。

## 选择资料

以下两种方式只选一种，**不要在同一个目录先初始化示例再覆盖学校资料**。

### A. 公开合成示例

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts/download_embedding_model.py --download
.\.venv\Scripts\python.exe -B -X utf8 scripts/prepare_demo.py
.\.venv\Scripts\python.exe -B -X utf8 scripts/check_environment.py --deep
```

下载固定版本的公开模型 `BAAI/bge-small-zh-v1.5`，约100MB以上，不下载学校内容。
合成示例位于 `examples/notices`，明确标为虚构，不能用于实际办事。
模型下载地址无法访问时请检查网络，不要关闭安全校验或换用来历不明的权重。

### B. 委托方学校资料

仅在私下收到 `campus-guide-client-data-PRIVATE.zip` 时使用。
先按压缩包内的 `委托方资料说明.md` 校验，再将其中的 `data` 文件夹放入全新源码目录。
公开源码仓库不应包含此资料包、其清单或内容。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts/download_embedding_model.py --download
.\.venv\Scripts\python.exe -B -X utf8 scripts/check_environment.py --deep
```

## 启动与配置

双击根目录 **启动网站.bat**，保持命令窗口打开。
它只监听 `127.0.0.1`，从8002–8010选择空闲端口，自动打开网页。
地址以窗口显示为准；接口文档在同地址 `/docs`。
回到命令窗口按 Ctrl+C 停止；关闭网页不会停止服务。

预览不需要 API Key。需要生成答案时：

```powershell
Copy-Item -LiteralPath .\模型配置.py.example -Destination .\模型配置.py
notepad .\模型配置.py
```

只在首次配置、且 `模型配置.py` 不存在时执行复制，不覆盖已有配置。
填写自己的 `LLM_API_KEY`，并核对 `LLM_BASE_URL` 与 `LLM_MODEL`。
默认官方 DeepSeek 地址为 `https://api.deepseek.com`，API模型标识 `deepseek-flash`；
实际可用模型以服务商当前控制台为准。配置只支持字面量赋值，不添加代码。
不要将真实配置发给开发者、放入仓库、截图或学校资料包。

按“输入问题 → 预览材料 → 核对全文与服务商 → 勾选外发 → 最终确认”操作。
详见 [网站使用说明](网站使用说明.md)、[验收标准](docs/交付验收.md)。

## 项目结构

| 路径 | 用途 |
| --- | --- |
| `app/` | 后端、网页和检索逻辑 |
| `scripts/` | 下载、解析、切分、向量、启动及核验工具 |
| `examples/notices/` | 可公开的合成示例 |
| `tests/test_release.py` | 无密钥、无付费模型的独立回归 |
| `constraints-lock.txt` | 已验证依赖的精确版本 |
| `模型配置.py.example` | 空密钥模板，复制后在本机填写 |
| `PACKAGE_MANIFEST.json` | 发布包逐文件大小及SHA256，不是数字签名 |

## 边界与维护

仅供**个人本机使用**，没有账号、权限、上传或OCR功能，禁止直接公网部署。
检索分数不是正确率；引用逐字匹配也不保证答案相关、完整或适用于当前政策。
学校数据只是采集时的历史正文，未附图片、附件或最新更新。
原项目真实模型三题记录不随公开包分发，独立人工评分未完成，不能据此宣称准确率。

更新前先停止网站，备份本机 `data` 和 `模型配置.py` 到私有位置。
升级使用新的解压目录和新建 `.venv`，不覆盖原环境、资料或索引；改资料后需重新解析、切分和向量化。
自有 TXT/PDF 可使用 `scripts/process_documents.py --input-dir 自有目录 --output-dir data/processed`，
然后运行 `scripts/chunk_documents.py` 和 `scripts/embed_documents.py`，均拒绝覆盖非空输出。
备份可能含学校内容和密钥，不得上传公开平台；丢失密钥应向服务商撤销重建。

安全边界与披露见 [SECURITY.md](SECURITY.md)，许可见 [第三方与许可](THIRD_PARTY_NOTICES.md)。
本地生成源码包不等于已获得公开学校数据的授权，也不等于已经选择开源许可证。
