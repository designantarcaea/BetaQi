# 残局测试

`endgame_test.py` 让被测的 AI 执红，从必胜残局出发，由 A.R.O.N.A. 执黑防守，按真实规则下完（将死、困毙、重复局面、60 回合无吃子）。

```powershell
py -3.12 endgame_test.py --who al1s                # 8 个基本残局
```

```powershell
py -3.12 endgame_test.py --who al1s --hard --no-tables
```

- `--hard`：6 个较难的残局。
- `--complex`：6 个残局库覆盖不到的局面。
- `--no-tables`：不用残局库。
- `--net 文件.npz`：测试指定的网络。
- `--repeat N`：每个局面下 N 次。

`endgame_values.py` 比较两个网络对这些局面的估值。它要用到 `al1s_training_gpu/` 里第 101 代和第 124 代的网络，这两个文件没有放进仓库。

## 结果文件（`results/`）

| 文件 | 日期 | 内容 |
|---|---|---|
| `endgame_before.txt`, `endgame_hard_before.txt` | 12-07 | 改进前：A.R.O.N.A. 全胜，AL-1S 炮仕胜单将失败、较慢 |
| `endgame_after_*.txt`, `endgame_arona_after_*.txt` | 12-07 | 加入衰减和杀棋检查之后 |
| `endgame_gen124_*.txt`, `endgame_repeat_101.txt`, `endgame_repeat_124.txt` | 12-08 | 第 124 代与第 101 代（车胜双象 0/6 的问题） |
| `endgame_step3_*.txt` | 12-08 | 残局库第 3 步：两个 AI 带表测试 |
| `endgame_step5_*.txt` | 12-09 | 残局库第 5 步：第 141 代不带表测试 |
| `endgame_complex.txt`, `endgame_complex_notables.txt` | 12-09 | 复杂残局，带表与不带表 |
| `endgame_easy_187.txt`, `endgame_hard_187.txt`, `endgame_complex_187.txt` | 12-09 | 第 187 代不带表：8/8、6/6、6/6 |

文件开头的路径已经换成 `<project>`（项目文件夹）和 `<development copy>`（当时用来测试的开发副本），其余内容与原始输出相同。
