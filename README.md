# BetaQi · 中国象棋与三个 AI

BetaQi 是一个用 Python 写的中国象棋程序，带有三个电脑对手。它是一份课程作业，要求 AI 使用蒙特卡洛树搜索（MCTS）。

![BetaQi 界面](docs/screenshot.png)

| AI | 方法 | 文件 |
|---|---|---|
| **A.R.O.N.A.** | Alpha-Beta 搜索（PVS、置换表、空着裁剪、LMR、静态搜索）+ 手写评估函数 | `arona.py` |
| **AL-1S** | AlphaZero 式 MCTS（PUCT）+ 残差卷积网络（8 块 × 96 通道，148 万参数），靠自我对弈训练 | `al1s.py` |
| **名もなき神々の王女** | 开局和中局由 AL-1S 下，进入残局后交给 A.R.O.N.A. | `princess.py` |

“A.R.O.N.A.” 和 “AL-1S” 是游戏《蔚蓝档案》（Blue Archive）中角色的名字，不是缩写。

## 功能

- **完整规则**：按《中国象棋竞赛规则》（2020 版）判定长将、长捉、闲着等重复局面，以及 60 回合无吃子和棋、双方都无进攻子力和棋。
- **界面**（pygame-ce）：双人对弈或人机对弈；可以执红或执黑；摆棋（Set Up）编辑任意局面；悔棋；认输；求和（AI 会根据自己的判断接受或拒绝）。
- **思考强度**：BASIC / ADVANCED / EXPERT / MASTER / RE:MASTER，每步 0.5～25 秒。
- **CPU / GPU**：AL-1S 在 CPU 上用 numpy 推理；装有 PyTorch 和 NVIDIA 显卡时可以切到 GPU。
- **残局库**：324 张表、约 75 亿个局面（一方一个进攻子 + 任意士象，对另一方任意士象），用逆向分析算出精确的胜负和步数。两个 AI 在搜索中都会查表。

## 运行

需要 Python 3.12，以及 `numpy` 和 `pygame-ce`：

```powershell
py -3.12 -m pip install numpy pygame-ce
```

```powershell
py -3.12 main.py
```

也可以直接运行 Releases 页面里的 `BetaQi.exe`（Windows，26.7 MB，不需要安装 Python；没有 GPU 功能）。

### 残局库（可选）

残局库有 7.5 GB，单个文件最大约 430 MB，超过了 GitHub 的限制，所以没有放进仓库。程序没有残局库也能正常运行。需要时可以自己生成（原作者的笔记本电脑用 18 个进程花了 2.8 小时）：

```powershell
py -3.12 tablebase.py build --workers 18
```

生成的文件放在 `tablebases/` 里；使用 `BetaQi.exe` 时，把 `tablebases` 文件夹放在 exe 旁边即可。`tablebases/log.txt` 是原来那次生成的完整记录。

## 测试

```powershell
py -3.12 test_xiangqi.py
```

```powershell
py -3.12 test_ai.py
```

```powershell
py -3.12 test_tablebase.py
```

## 训练 AL-1S

- `train_al1s.py`：最早的小网络（全连接，98 万参数），在 CPU 上训练：先模仿 A.R.O.N.A.（热启动），再自我对弈。
- `train_al1s_gpu.py`：现在用的残差网络，用 PyTorch 在 GPU 上训练：
  1. 先用热启动数据预训练；
  2. 再批量自我对弈，每一代用最近的对局更新网络；
  3. 对局走进残局库覆盖的局面时，直接按表判定结果（和 Leela Chess Zero 类似）。

```powershell
py -3.12 train_al1s_gpu.py all --until 08:00 --workers 18 --lr 5e-5
```

最终网络（第 187 代）在 `al1s_weights.npz`，旧的小网络在 `al1s_weights_mlp.npz`。训练一共下了约 33 万盘自我对弈，各代网络和对局数据合计约 3 GB，没有放进仓库，但完整的训练日志保留了：

- `al1s_training/log.txt`：CPU 小网络
- `al1s_training_gpu/log.txt`：GPU 残差网络，第 1～187 代
- `al1s_training_gpu/eval_log.txt`：与 A.R.O.N.A. 的对局测试
- `paper_al1s_draft/loss_by_gen.csv`：每一代的损失

## 论文

两篇中文论文，面向学过微积分和线性代数的大一学生，详细解释程序和其中的数学：

- `ARONA_paper_zh.docx` / `.pdf`：A.R.O.N.A. 与 Alpha-Beta 搜索
- `AL1S_paper_zh.docx` / `.pdf`：AL-1S、MCTS、神经网络与自我对弈训练（44 页）

AL-1S 论文的源文件、公式转换工具和作图脚本在 `paper_al1s_draft/`。

## 开发记录

- `HISTORY.md`：从第一步到现在的完整时间线，包括每次训练的结果和每个设计决定。
- `records/endgame_tests/`：残局测试脚本和各代网络的测试结果。
- `_backup_before_AL-1S/`：加入 AL-1S 之前的代码。

## 文件

| 文件 | 内容 |
|---|---|
| `main.py` | 界面 |
| `xiangqi.py` | 规则（走法、将军、重复局面判定、和棋） |
| `ai.py` | AI 模型列表 |
| `arona.py` | A.R.O.N.A.：快速棋盘、Alpha-Beta 搜索、评估函数 |
| `al1s.py` | AL-1S：MCTS、网络推理（numpy / PyTorch） |
| `princess.py` | 名もなき神々の王女 |
| `tablebase.py` | 残局库的生成和查询 |
| `train_al1s.py`, `train_al1s_gpu.py` | 训练 |
| `test_*.py` | 测试 |
| `BetaQi.spec` | 用 PyInstaller 打包 exe：`py -3.12 -m PyInstaller BetaQi.spec` |
| `img/` | 棋盘和棋子图片 |
