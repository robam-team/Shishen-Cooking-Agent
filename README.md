# 食神（Shishen）烹饪 Agent

**食神（Shishen）是老板电器研发的烹饪 Agent。** 通过面向烹饪领域的垂域训练，食神在较小的模型参数规模下，实现了对中式菜肴、食材搭配与烹饪技法的深入理解，在烹饪问答任务中，展现出与部分开源大模型相当甚至更优的表现。

## 烹饪问答能力验证

为验证食神在烹饪领域的专业能力，我们选用面向中国饮食文化理解的多模态评测基准 [FoodieQA](https://github.com/lyan62/FoodieQA)，从单图问答、多图问答和文本问答三个维度，与多款通用大模型进行对比评测。

| 系统或模型 | 单图问答（SIVQA） | 多图问答（MIVQA） | 文本问答（TextQA） |
|:---|---:|---:|---:|
| **食神烹饪 Agent** | **90.62%** | 91.32% | **88.94%** |
| Qwen3.5-27B | 70.31% | 91.32% | 69.93% |
| Qwen3.5-Plus | 75.78% | **92.80%** | 80.28% |
| Qwen3.8-Flash | 82.42% | **92.80%** | 80.43% |
| Doubao Seed-2.1-Pro | 81.25% | 92.31% | 84.54% |
| deepseek-v4.1-flash | 74.61% | **92.80%** | 83.69% |

评测结果显示，食神在单图问答和文本问答两项任务中的准确率均位居表中首位，多图问答表现与主流通用大模型接近。

> 以上结果来自团队内部测试，食神的评测对象为完整的烹饪 Agent。各项最高准确率以粗体标出。

## 快速开始

你可以使用本仓库的客户端调用食神 API，并在本地依据 FoodieQA 标准答案计算三类题目的准确率。客户端已预设服务地址并附带公开证书。完成本地数据检查后，可[通过邮件申请限时 Token](#request-token)。

推荐使用 **Python 3.12**，最低要求为 Python 3.10。所有命令均在仓库根目录运行。Windows、macOS 和 Linux 共用一份 [requirements.txt](requirements.txt)，其中固定了 HTTPX、httpcore 和 PyYAML 的版本。

### 安装依赖

如已配置 Python 虚拟环境，可直接执行 `python -m pip install -r requirements.txt`。首次使用建议按系统选择下方一组命令，创建并激活独立环境。

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

使用 Windows CMD 时，将第二行换成 `.venv\Scripts\activate.bat`。若没有 `py` 启动器且 `python` 已指向目标版本，第一行可用 `python -m venv .venv`。

**macOS / Linux（Bash 或 Zsh）**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

若 `python3` 已指向目标版本，也可用 `python3 -m venv .venv`。后续命令在已激活的环境中执行。

**HTTPS 兼容性**　Windows 11 上已用 Python 3.12.16 和 OpenSSL 3.5.10 通过接口检查。pip 安装项目依赖时不会替换 Python 或它加载的 OpenSSL。若遇到 `Connection reset or aborted`，可用以下命令查看当前环境版本。

```bash
python -c "import platform, ssl; print(platform.python_version(), ssl.OPENSSL_VERSION)"
```

### 1. 准备题目与图片

请自行从 [FoodieQA 官方数据页](https://huggingface.co/datasets/lyan62/FoodieQA) 获取访问权限并下载数据。解压后，默认目录如下。

```text
FoodieQA/
├── images/
├── sivqa_tidy.json
├── mivqa_tidy.json
└── textqa_tidy.json
```

```bash
python inference.py --check-only
```

本地检查会读取题面、核对图片路径和文件头，计算图片摘要，不访问 API。如需单独评测某一题型，可加 `--task textqa`、`--task sivqa` 或 `--task mivqa`，只需准备对应文件。文本问答任务无需准备图片。

<a id="request-token"></a>

### 2. 申请和使用限时 Token

**申请邮箱**　[zweidong02@gmail.com](mailto:zweidong02@gmail.com?subject=%E9%A3%9F%E7%A5%9E%20FoodieQA%20%E8%AF%84%E6%B5%8B%20Token%20%E7%94%B3%E8%AF%B7)

请在准备好数据后发邮件给食神团队。建议写明计划开始评测的时间，以便团队安排 Token 签发时间。邮件示例如下。

> **主题**　食神 FoodieQA 评测 Token 申请
>
> 你好，我已完成本地数据检查，计划于［日期］［时间］开始评测，希望领取一个限时 Token，谢谢！

团队签发后会回复申请邮件，附上**一次性领取链接**和 **Token 到期时间**。领取时请注意以下两点。

- Token 仅可通过该链接查看一次。请在关闭页面前复制完整 Token，妥善保管至评测结束。请勿转发链接或将 Token 粘贴到 GitHub Issue、截图或邮件中。
- Token 默认从**签发时**开始计时，有效期为 **5 小时**，具体以回信为准。领取时间不会改变到期时间。有效期内可重复调用 API。若链接无法领取或怀疑凭证泄露，请直接回复原邮件，请团队吊销并补发。

在终端运行以下命令，按提示粘贴 **Token 原文** 并回车。输入时不会回显。请勿粘贴领取链接或添加 `Bearer` 前缀。

```bash
python inference.py --check-api
```

此命令用于验证 HTTPS 证书、Token 有效性、支持的题型及服务状态，无需上传数据。客户端不会保存交互输入的 Token，下次运行推理时需再次输入。

如果遇到 `ConnectError` 或代理连接失败，可以用以下命令测试直连。

```bash
python inference.py --check-api --no-proxy
```

若直连测试成功，请在后续推理命令中添加 `--no-proxy` 参数。

`--no-proxy` 仅对本次命令生效。它会跳过系统和环境变量中的代理，仍会校验 HTTPS 证书和域名。需要经过代理才能访问服务的网络请保留默认设置。

如果没有激活虚拟环境，也可以直接指定它的 Python 解释器。

| 系统 | 直连检查命令 |
|---|---|
| Windows | `.\.venv\Scripts\python.exe inference.py --check-api --no-proxy` |
| macOS / Linux | `./.venv/bin/python inference.py --check-api --no-proxy` |

<details>
<summary>可选 · 在当前终端只输入一次 Token</summary>

如需连续运行多条命令，可在当前终端设置一次 `SHISHEN_API_TOKEN`，之后无需重复输入。请勿将 Token 写进公开配置文件。

**Windows PowerShell**

```powershell
$token = Read-Host "Token" -AsSecureString
$env:SHISHEN_API_TOKEN = [System.Net.NetworkCredential]::new("", $token).Password
Remove-Variable token
```

**Bash**

```bash
read -rsp 'Token: ' SHISHEN_API_TOKEN && export SHISHEN_API_TOKEN
echo
```

任务完成后，可在 PowerShell 执行 `Remove-Item Env:SHISHEN_API_TOKEN`，在 Bash 执行 `unset SHISHEN_API_TOKEN`。

</details>

### 3. 试跑与全量评测

确认数据允许远程处理后，建议先对每种题型进行单题测试，再运行全量评测。

```bash
python inference.py --task all --limit 1
python inference.py --task all
python evaluate.py --task all --strict
```

客户端会依次完成三种题型的推理任务，并自动下载和保存结果。支持断点续跑，在输入数据、配置及结果目录保持不变的情况下，已保存结果的题目不会重复提交。

每类任务的原始回答保存为 `results/<task>_predictions.json`。以下为模拟返回结果，包含正常回答、无法解析的回答和调用失败。选项解析由 `evaluate.py` 在本地完成。

```json
{
  "task": "textqa",
  "results": [
    {"question_id": "example-1", "response": "答案是B。"},
    {"question_id": "example-2", "response": "无法判断"},
    {"question_id": "example-3", "response": "", "error": true}
  ]
}
```

### 计分规则

SIVQA、MIVQA 和 TextQA 分别计算准确率。**准确率 = 答对题数 ÷ 该任务原始题目总数 × 100%**，百分比保留两位小数。

- **题号匹配**。按 `question_id` 或 `qid` 将预测结果与原题对应，结果顺序不影响得分。选项 A、B、C、D 分别对应 0、1、2、3。
- **答案提取**。从 `response` 中优先识别“答案为”或“答案是”后面的选项，其次依次查找括号内的选项、英文 `Option` 后的选项、最后出现的大写字母 A–D。旧版结果中的有效 `pred` 或 `prediction` 字段优先于 `response`。
- **缺失与错误**。缺少预测、接口报错或无法解析答案的题目均按回答错误处理。使用 `--limit` 试跑时，分母仍为原题文件中的总题数。
- **重复与异常题号**。默认保留同一题号的最后一条结果。未知题号和无题号记录单独统计，不计入正确数。正式复测建议使用 `--strict`，遇到缺题、重复题号、未知题号或无题号记录时终止评分并提示异常。

## 数据与引用

本项目为独立技术研究与评测项目，与 FoodieQA 原作者无隶属或背书关系。FoodieQA 数据集由原作者管理，本仓库不包含任何原始数据。请使用者自行获取数据集访问权限，并遵守其[使用条款](https://huggingface.co/datasets/lyan62/FoodieQA)及许可协议。

Wenyan Li et al. (2024). [FoodieQA: A Multimodal Dataset for Fine-Grained Understanding of Chinese Food Culture](https://aclanthology.org/2024.emnlp-main.1063/). EMNLP 2024. [官方仓库](https://github.com/lyan62/FoodieQA) · [数据集许可 CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
