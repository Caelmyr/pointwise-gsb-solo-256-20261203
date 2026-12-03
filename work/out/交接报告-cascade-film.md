# QuenchMap 两段级联诊断 · 换膜对读 · 选板与收件复核交接报告

- 任务：`Pressure transient versus film lag`（twin-reservoir-benchtop，分支 gsb_solo_256_5）
- 工卡/明示程序原件：`data/cascade-film-inputs/work-card.json`（sha256 见主 Finding）
- 分析日期：2026-12-03（本机）
- 分析人：值班分析（Claude Code 协助复算）；**最后领用签字按工单留给另一人，本报告不代签**
- 工作台：QuenchMap 本地服务 `http://127.0.0.1:20659/`（数据库 `/workspace/work/quenchmap-data/quenchmap.sqlite`）

---

## 0. 一句话结论

两处涂层在上游 1.10 s 实阶跃后"慢一拍"，是**两段串联滞后**共同造成的：先有各隔段真气压对上游表的一阶响应（气路时常数），再有膜对当地气压的一阶响应（膜时常数 ∝ 实厚²）。换膜对读（run-11 d=1.00 与 run-12 d=1.50，同一气路）把两者分开后，恢复出的整参数为：

| 隔段（工作卡 ROI，零基含首不含尾） | 气路时常数 a | 单位厚膜系数 k | 膜 τ = k·d²（采用整参数） |
|---|---|---|---|
| 左 · 快速跳变站 rows[15,23) cols[10,18) | **≈ 0.10 s**（拟合 0.095–0.102） | **≈ 0.17 s**（拟合 0.165–0.171） | plate-21 d=0.80 → **0.109 s**；run-11 d=1.00 → 0.170；plate-61 d=1.35 → 0.310；run-12 d=1.50 → 0.383 |
| 右 · 稳压站 rows[15,23) cols[32,40) | **≈ 0.14 s**（拟合 0.141） | **≈ 0.25 s**（拟合 0.251–0.252） | plate-21 → 0.160；run-11 → 0.250；plate-61 → 0.456；run-12 → 0.563 |

两块可领板**各自只满足一项硬指标，没有一块能兼做两项**；一个整片安装位下，采用：

> **装机 plate-21.zip（实厚相对值 0.80）承担左侧短跳变跟踪**：其左区真实膜时常数 ≈ **0.109 s ≤ 0.145 s**（Bootstrap 95% 上界 0.112 s，P(≤0.145)=1.000）。
> **收件原档 hold-21.zip 的独立接收室 tap-2（同一表、同一物理位 column-row [54,28]）隔离 0.6000 s 实际绝压下降 0.3758 kPa ≤ 2.0 kPa**，两实表值齐、时钟合规。
> 按工单规则本链判定 **"收"（分析复核通过），待第二人领用签字后生效**。

plate-61.zip 是**右侧稳压读单的合格备用板**：step-12 的 42 µs 门（counter 28089，start 42.0–stop 46.0 µs，dose 0.991）右区本地 dark/flat + 实剂量校正中位 **≈ 1402 ADU ≥ 800**；但其左区膜 τ ≈ 0.310 s ≫ 0.145 s，不能跟短跳变。plate-21 同口径右区中位仅 **≈ 698 ADU < 800**（三个 plate-21 组 hold 档复现 700.5–700.6），按"低了不能留读单"，**plate-21 不用于右侧稳压读单**。

---

## 1. 原件保全与"普通校准/既有压力读数照常复算"

### 1.1 十个原件全部原样入库（QuenchMap Library，不可变字节 + sha256）

`/workspace/work/quenchmap-data/quenchmap.sqlite` 中 10 个 capture（即原始 ZIP 字节，App 可 Reopen / 下载原 ZIP / 导出 gauges.csv）：

| 原件 | 角色 | zip sha256（前16） | capture id |
|---|---|---|---|
| run-11.zip | 换膜对读包 A，d=1.00 | `49673045c3041655…` | cap-49673045c30416555d11ea7ca4b8 |
| run-12.zip | 换膜对读包 B，d=1.50 | `3bb3881fc39dfb40…` | cap-3bb3881fc39dfb4045b25dc6c83e |
| plate-21.zip | 可领板 21 独立装机档，d=0.80 | `4b862c5836278a6b…` | cap-4b862c5836278a6b25d23e124f29 |
| plate-61.zip | 可领板 61 独立装机档，d=1.35 | `ee0cf994b32af80c…` | cap-ee0cf994b32af80c1d8fd160e4d1 |
| hold-21/22/23.zip | plate-21 组三份收件原档 | `2cf7c8b8…` / `e32b2601…` / `039dc342…` | cap-2cf7c8b8… / cap-e32b2601… / cap-039dc342… |
| hold-61/62/63.zip | plate-61 组三份收件原档 | `cd051bea…` / `707b4b85…` / `ee6d3c3b…` | cap-cd051bea… / cap-707b4b85… / cap-ee6d3c3b… |

原始输入目录 `data/cascade-film-inputs/` 未做任何写入；解压副本在 `/workspace/work/extract/<name>/`，分析脚本全部在 `/workspace/work/scripts/`（与不可信解压数据分目录，Python 以 `-I` 隔离模式运行并显式加载依赖路径）。

### 1.2 普通校准（每档自带 train/witness）已复算并 Save finding

用 QuenchMap 自有管线（`native.parse_capture` → `detector.calibrate` 暗/平场 → `decay.fit` 7 个原始有限快门门 → `calibration.calibrate` 四系数物理模型 `r=c0+cT(T−24)+cO·pO2+cTO(T−24)·pO2`，12 个 train 实表 22/42/65/87 kPa × 19/24/31 °C，`independent-52` 为排除 witness）：

| 档 | witness 52 kPa 独立校核最大绝对误差 |
|---|---|
| run-11 | 0.109 kPa |
| run-12 | 0.259 kPa |
| plate-21 | 0.318 kPa |
| plate-61 | 0.080 kPa |
| hold-21/22（同光学字节） | 0.191 kPa |
| hold-23 | 0.147 kPa |
| hold-61/62（同光学字节） | 0.427 kPa |
| hold-63 | 0.096 kPa |

全部远小于 App 的 2.5 kPa 持证门限，普通校准有效。库内共 **23 个 saved finding**：4 个主档 calibration + 4 个 step-12 普通绝对压力 + 8 个主档×左右区原生 `transient` 单段时滞 + 6 个 hold 档 calibration + **1 个主审计单 `cascade-film-audit`（run-85842cef008a98149907dd1d19fa）**。

**复现验证**：对 plate-21 左区 transient 发现调用 `POST /api/results/run-50d1c5f1…/reproduce`，返回 `ok=true`，recipe/report/5 个图层全部 `max_abs=0.0`（逐字节复现）；plate-21 calibration 的 Evidence ZIP 通过 `/api/exchange/inspect` 校验（原字节哈希 + 重算一致）。

step-12 末时点普通绝对压力（App `pressure` 操作，当帧真实温度/氧分、P=pO2/xO2、保留原 mask）全区中位：run-11 67.71、run-12 67.13、plate-21 68.00、plate-61 67.57 kPa，与上游实表平台 ≈68.0 kPa 一致。

---

## 2. 两段串联级联：方法与联合核账

### 2.1 模型（严格按工卡 law）

```
a · dPgas/dt   = Pup − Pgas      （隔段真气压对上游实阶跃的一阶响应）
b · dPopt/dt   = Pgas − Popt     （膜对当地气压的一阶响应）
b = k_zone · d²                  （k_zone=单位厚膜时常数；d=observation.json independent_film_gauge.relative_thickness）
```

- 阶跃时刻 `t0 = drive_clock.upstream_step_s = 1.10 s`，时钟 `bench-clock-a`（上游 tap-1 与相机 state 同钟；tap 行时钟比 state 钟快 0.0011 s，13 个 step 状态 tap 行严格单调、同一物理像素 column=3,row=31）。
- 输入平台用同档 tap-1 实表稳健中位：阶前（step-0/1，t<1.1）≈ 35.97–36.02 kPa；阶后（step-2…12）≈ 67.99–68.00 kPa。
- 观测序列：step-0…step-12 共 13 个物理状态，时间取 `states[*].time_s` = 1.00, 1.06, 1.10, 1.14, 1.19, 1.26, 1.34, 1.47, 1.62, 1.83, 2.08, 2.50, 3.05 s（相对阶跃 −0.10…+1.95 s）；每状态先经 App 普通压力反演得到全图，再在工作卡 ROI 的 64 个有效原生站点取中位（每点 n_valid=64）。
- 阶跃响应解析解（x=max(t−t0,0)，a≠b）：
  `o(x)=1 − (a·e^{−x/a} − b·e^{−x/b})/(a−b)`，`Popt=P0+(P1−P0)·o`；a=b 时取双极点极限 `1−e^{−x/a}(1+x/a)`。
- 拟合用 `scipy.optimize.least_squares`（多起点、工卡界 a∈[0.03,0.7]、k∈[0.04,0.9]），全部 13 时点一起核；脚本 `/workspace/work/scripts/fit_cascade.py`、`refine_fit.py`，原始序列 `/workspace/work/out/traces.json`。

### 2.2 换膜对读（run-11 / run-12，工卡指定 opening_originals）

同气路、同钟、同上游表；换膜只改厚度（1.00→1.50，b 比应为 2.25），故每区共用 a_zone 与 k_zone：

| 区 | a_gas (s) | k (s/单位厚) | b_run11=d1.0 (s) | b_run12=d1.5 (s) | RMSE (kPa) | corr(a,k) |
|---|---|---|---|---|---|---|
| 左 | 0.1020 | 0.1653 | 0.1653 | 0.3720（=0.1653×2.25） | 0.233 | −0.916 |
| 右 | 0.1410 | 0.2524 | 0.2524 | 0.5678 | 0.258 | −0.914 |

### 2.3 全部有证时点一起核：四块实板联合精修 + 板自有迹线交叉验证

把 plate-21(d=0.80)、plate-61(d=1.35) 也按同一厚度²律并入（每区 4 条迹线 × 13 点 = 52 点），并对每块板用**自己的迹线、固定对读得到的 a** 单拟合 b：

| 区 | 联合 a (s) | 联合 k (s) | 各板 b=k·d² (s) | 板自有迹线固定 a 拟合 b（k 反推） |
|---|---|---|---|---|
| 左 | 0.0952 ± 0.010 | 0.1706 ± 0.010 | 21: **0.1092**；11: 0.1706；61: **0.3110**；12: 0.3839 | plate-21 b=0.1008（k=0.1575，RMSE 0.220）；plate-61 b=0.3042（k=0.1669，RMSE 0.220） |
| 右 | 0.1413 ± 0.014 | 0.2510 ± 0.015 | 21: 0.1607；11: 0.2510；61: 0.4575；12: 0.5648 | plate-21 b=0.1606（k=0.2509，RMSE 0.297）；plate-61 b=0.4547（k=0.2495，RMSE 0.155） |

四厚度（0.8/1.0/1.35/1.5）下反推出的 k 高度一致，说明**分区气路常数不随换膜、膜 τ 按实厚平方**的工卡关系在全部有证时点成立。采用恢复出的整参数（左 a=0.10、k=0.17；右 a=0.14、k=0.25）回代全部 52 点：左区 RMSE 0.265 kPa、右区 0.255 kPa（与区域中位噪声同量级；plate-21 左链逐点残差最大 +0.80 kPa，其余多在 ±0.5 内）。

> 模型比较：强行让左右共用一个 a 但保留分区 k，RMSE 升到 0.356 kPa；强行共用 k（含共用 a）RMSE 0.502 kPa。数据支持**两个隔段各有气路时常数、两个涂层站位各有单位膜系数**（与"twin-reservoir"和两个命名站位一致）。

### 2.4 单趟可互换性：哪些值不能归给膜

- 任一档/任一区单独做两段自由拟合时，a 与 b 强相关（8 个单趟拟合相关系数 **−0.899 … −0.997**），存在明显脊线：多组 (a,b) 给出几乎相同的 RMSE。
- 典型反例 **plate-61 右区单趟**：自由拟合得 `a=0.4517 s, b=0.1433 s`（RMSE 0.154），即把慢尾归给气路、膜很快；而换膜对读+厚度律给出 `a_R≈0.14 s, b≈0.456 s`（气路较快、厚膜慢），受约束模型 RMSE 0.155——两者拟合优度无差别。plate-21 左区单趟相关系数高达 −0.997（a=0.089/b=0.114）。
- QuenchMap 原生 **单段** `transient`（把 tap-1 阶跃直接当 P、单指数拟合，已按常规存为 8 个 finding 并可 Reproduce）给出的是**两段合并的表观总滞后**，不是膜常数：

| 站位 | run-11 左/右 | run-12 左/右 | plate-21 左/右 | plate-61 左/右 |
|---|---|---|---|---|
| App 单段 τ（s，区域中心点） | 0.302 / 0.449 | 0.517 / 0.796 | **0.227 / 0.395** | **0.445 / 0.653** |

- **可归因性边界（按工单要求明示）**：
  1. 只看一趟时，`a`（隔段气压）与 `b`（膜）不可分离，任何"膜时滞"数值（包括 App 单段 τ）都**不能单独归给膜**；
  2. 借助 run-11/run-12 同气路换膜、厚度比已知（b₂/b₁=d₂²/d₁²=2.25）且 a 不随膜变，联合核账才能把 `a_zone` 与 `k_zone` 分开；四个厚度交叉验证后，膜常数 b(d) 的归属才成立；
  3. 即便如此，a 与 k 的联合相关仍约 −0.90，气路绝对值的系统不确定度约 ±0.01–0.015 s（拟合 SE）；但**选板判据落在膜 b 上且余量很大**（见 §3），结论不受该协方差影响。

---

## 3. 两块成膜板各能干什么（含采用板自己的厚度/实钟/原门）

判据严格按工卡 `installation`：左用途 `maximum_left_film_time_constant_s=0.145`；右用途 `right_brightness`：state=step-12、`opening_microseconds=42`（门日志中 `start_us=42.0, stop_us=46.0` 的那扇门，counter 28089，dose=0.991），基准为"native same-gate dark/flat and actual dose normalized signal；preserve that gate's original mask"。计算用 App `detector.observe` 的标准校正：`(raw − dark 中位) / (flat gain × 该门实测 dose)`，统计在右 ROI 内、经该门原始 support 与暗/平场支持/未削顶过滤后的 64 个有效站点中位（门全幅原始 support 2518/2520）。

### 3.1 左侧短跳变能力（真实膜 τ，级联分离值）

| 板 | d（本机实尺） | 左区膜 τ 点估 (s) | Bootstrap 95% CI (s) | 上限 | 判定 ≤0.145 |
|---|---|---|---|---|---|
| **plate-21** | 0.80 | **0.109**（联合律）/ 0.101（自有迹线固定 a） | [0.106, 0.112]，Bootstrap max 0.113 | 0.113 | ✅ **通过（余量 ~0.032 s）**，P=1.000 |
| plate-61 | 1.35 | **0.310**（联合律）/ 0.304（自有迹线） | [0.301, 0.318]，min 0.299 | — | ❌ **不通过（约 2.1× 限值）**，P=0.000 |

注意：若误用 App 单段表观 τ（plate-21 左 0.227 s）去卡 0.145 会错误地否掉 plate-21；工单的 0.145 是"**实膜时常数**"，即第二段 b（工卡 cascade unknowns 与厚度平方律所定义），本报告与主 Finding 均按此口径，第二人复核时须用主单中的级联 b，而非单段 τ。

### 3.2 右侧稳压读单的实光量（step-12 · 42 µs 门 · 右 ROI 校正中位 ADU）

| 板/档 | dose+暗平场归一中位 (ADU) | 仅暗/平场校正（不除 dose） | 门原始 mask 中位 | 判据 ≥800 |
|---|---|---|---|---|
| **plate-21.zip（装机原件）** | **698.09** | 691.81 | 698.09 | ❌ **低 101.9 ADU，不能留读单** |
| hold-21 / hold-22（同板收件档） | 700.59 | — | — | ❌ 一致复现 |
| hold-23（同板另一回件） | 700.53 | — | — | ❌ 一致 |
| **plate-61.zip（装机原件）** | **1402.46** | 1389.83 | 1402.46 | ✅ **通过（余量 602）** |
| hold-61 / hold-62 | 1404.31 | — | — | ✅ |
| hold-63 | 1404.35 | — | — | ✅ |
| 参照 run-11 (d=1.00) 右 | 1136.30 | 1126.08 | — | ✅ |
| 参照 run-12 (d=1.50) 右 | 1405.84 | 1393.19 | — | ✅ |

同扇门在左 ROI 的中位对所有板都 ≈ 1540–1546 ADU（plate-21 1541.36、plate-61 1543.32），说明 plate-21 的短板是**右稳压站位该 42 µs 门的本地光量/厚度响应**，而非全板无光或校正错误；不同校正口径（是否除 0.991 dose、是否叠加检测器有效性过滤）下判定不变。

### 3.3 选择

- 能力矩阵：**plate-21 = 左快跳变✅ / 右稳压读单❌（光量不足）**；**plate-61 = 左快跳变❌（膜太慢）/ 右稳压读单✅（光量充足）**。没有一块板同时满足两项 → "能兼做"不成立。
- 本班任务主线是上游跳变后的瞬态/膜滞诊断，且交班只有**一个整片安装位**、左侧是工卡命名的 `left fast-transient station`（短跳变跟踪是本次问题的直接用途），故**采用 plate-21 装机并指定左侧快速跟踪用途**；右侧稳压读单在该装机下按硬规则不留（光量 698<800）。
- **plate-61 不丢弃**：作为右侧稳压用途的合格实板与完整备选链（plate-61.zip + hold-61.zip，压降 0.3358 kPa）全部结果已存入同一主 Finding，旧单重开即可换装机/收件（见 §5）。

---

## 4. 独立接收室隔离保压审计（第二人必核项）

方法严格按工单与工卡 `retention_receipt`：在收件原档中查**同一个接收表 `tap-2`** 与**同一物理位置 `original_probe_column_row=[54,28]`**（QuenchMap 坐标约定 pixel=[column,row]，网格 60 列×42 行，故 JSON `pixel:[54,28]` = 第 54 列、第 28 行，合法且不在上游光学两 ROI 内）；**只**用 `latch`（隔离起点）与 `check`（0.60 s 后）两档 tap-2 的**实际绝压**算 `ΔP = P_latch − P_check`；时钟容差 0.01 s；限值 2.0 kPa。不使用任何光学窗读数（本机光学窗看的是上游试验片）。

| 收件档 | tap-2 latch 绝压 (kPa) / 表钟 (s) | tap-2 check 绝压 (kPa) / 表钟 (s) | 表钟间隔 (s) | 压降 (kPa) | 同位同表 | 裁定 |
|---|---|---|---|---|---|---|
| **hold-21.zip（plate-21 采用件）** | 68.008055 @4.0011 | 67.632254 @4.6011 | 0.6000 | **0.3758** | ✅ [54,28] | **界内 → 支持"收"** |
| hold-22.zip（plate-21 回件） | 68.008055 @4.0011 | 62.882254 @4.6011 | 0.6000 | **5.1258** | ✅ | **压降>2 → 退回** |
| hold-23.zip（plate-21 回件） | 68.008055 @4.0011 | —（无 tap-2 check 行；check 状态仅有 tap-1） | — | 缺 | 仅 latch | **缺必要实表 → 指出缺处，不能计降** |
| hold-61.zip（plate-61 备选件） | 67.979472 @4.0011 | 67.643712 @4.6011 | 0.6000 | **0.3358** | ✅ | 界内（备选链可用） |
| hold-62.zip（plate-61 回件） | 67.979472 @4.0011 | 62.893712 @4.6011 | 0.6000 | **5.0858** | ✅ | **压降>2 → 退回** |
| hold-63.zip（plate-61 回件） | 67.979472 @4.0011 | —（无 tap-2 check） | — | 缺 | 仅 latch | 缺证 |

补充：六档的 latch/check state 钟为 4.0/4.6 s（间隔 0.60），tap 表钟统一 +0.0011 s，间隔恰为 0.6000 s，均在 ±0.01 容差内；所有档的原门/时钟/温氧数组完整且通过 QuenchMap 导入校验（`parse_capture` 全量哈希与结构校验）。

**采用链判定**：plate-21 的采用用途（左快跳变膜 τ 合格，§3.1）仍有本档原证；其对应首选收件 hold-21 两实表值齐、表位一致、时钟合规、压降 0.3758 kPa < 2 kPa → 满足"压降在界内且采用项仍有证才收"。
**回件切换记录**：plate-21 组内 hold-23 缺 check 实表（已指明缺 `tap-2 @check` 档），按工单"换另一回件要按本次原证重读"，改从 hold-21.zip 原始字节重读（本报告全部数字均由脚本直接读原始 ZIP/解压件复算）；hold-22 虽表位时钟齐全但压降超限，若被当作本次隔离收件应**退回**。plate-61 组完全同构（hold-61 收 / hold-62 退 / hold-63 缺）。
**风险提示（工单明示）**：plate-21 光学采用项合格只证明上游试验片膜响应；独立接收室是否保压完全由 hold-21 tap-2 两档实表回答——本次答案是保压（0.38 kPa/0.60 s，约 0.55% 相对压降）。

---

## 5. Save finding 落库与"打开旧单可换装机/收件"

- 主 Finding：**`run-85842cef008a98149907dd1d19fa`**，operation `cascade-film-audit`，stage=saved，label《Save finding · 两段级联换膜对读 + plate-21 左用 + hold-21 收件》。
  - 绑定原件：run-11.zip + run-12.zip（input_sha256 与库内 capture 行一致，经 `_verify_input_binding`）；summary 内另存全部 10 个原件 sha256/capture id、工卡 sha、全部轨迹/拟合/亮度/收件审计、采用决定与备选链、第二人复核清单（signatory=null）。
  - 图层：附带 plate-21 左区官方 transient 的 5 张 42×60 数值层（coating-time 等，可在 UI 选层出图/取点/导出像素 CSV）。
  -  frozen pack：`/workspace/work/out/cascade-film-audit.pack.zip`；浏览器清单：`/workspace/work/out/master_finding_manifest.json`；Evidence 包（含 run-11/run-12 原 ZIP、analysis.zip、report.csv、图层 PNG）：`/workspace/work/out/master-evidence.zip`（HTTP `…/api/results/run-8584…/evidence.zip` 已验证 200）。
- 同库另有 22 个原生 saved findings（校准/普通压力/单段时滞/hold 校准），每个都绑定对应原始 capture，UI 中 **Saved findings → 选单 → Reopen** 可恢复全部选项与图层；**Reproduce** 已验证逐字节复现。
- 服务：`python3 -I /workspace/work/scripts/run_server.py`（监听 127.0.0.1:20659，数据目录 `/workspace/work/quenchmap-data`）；当前已在后台运行，浏览器打开 <http://127.0.0.1:20659/> 即可在 Saved findings 下拉看到主单与各常规单。
- **换装机/收件的路径**（旧单保留了全部原证与两边结果）：
  1. 换 **plate-61 + 右侧稳压**：库内打开 capture `plate-61`（cap-ee0cf994…）及其 saved《普通绝对压力 step-12 plate-61》《单段膜时滞 transient plate-61 · right》《普通校准 plate-61》；采用指标直接用主单 §plate_capability.plate-61 与 §4 hold-61（压降 0.3358 kPa，合格）。
  2. 换 **收件档**：主单 summary `retention_receipts` 含六档完整审计；改用 hold-22/hold-62 会触发 >2 kPa 退回；hold-23/hold-63 缺 check 实表不可计降，需补件或换 hold-21/hold-61 按原证重读。
  3. 全部数值可由 `/workspace/work/scripts/` 下脚本从原始 ZIP 一键重算（`extract_traces.py → fit_cascade.py → refine_fit.py → persist_and_report.py`）。

机器可读结果：`/workspace/work/out/traces.json`（逐 state 压力中位+校准+亮度）、`cascade_fit.json`（单趟脊线/对读/板拟合）、`cascade_refined.json`（四档联合+Bootstrap）、`receipt_audit.json`（六收件档）、`persist_summary.json`（23 单 id 与原生单段 lag）。

---

## 6. 给第二领用签字人的复核要点（详见《第二人领用复核签字单.md》）

1. 重核已采用用途：plate-21.zip 字节哈希与库一致；用其自有 d=0.80、bench-clock-a 1.10 s 上游实钟、原门复算左区膜 τ≈0.109 s ≤ 0.145 s（注意口径是级联第二段 b，不是 App 单段 0.227 s 表观值）。
2. 重核实光量：plate-21 step-12 counter 28089 的 42 µs 门右区校正中位 ≈698 ADU（<800，故该板不得用于右侧读单）；plate-61 ≈1402 ADU 为右侧合格备选。
3. 独立接收室：hold-21 tap-2 @ column-row[54,28] 两档 68.0081→67.6323 kPa，Δt=0.6000 s，压降 0.3758 kPa ≤ 2.0；确认光学窗（上游试验片）与接收室证据相互独立。
4. 若改判 plate-61+右：改按 plate-61 原证与 hold-61（压降 0.3358）复核；hold-62 退回、hold-63 缺证。
5. 签字栏在签字单文件中，由该另一人填写姓名/时间/结论；本分析单状态为"分析完成、待第二人签字"。

## 7. 边界与声明

- 全部数据为工卡所述程序生成的惰性隔段/成膜板原件（README-use.txt 明示），结论是对这批原证的条件性核算；参数不确定度以拟合 SE/Bootstrap 与实表 sd（0.065 kPa）、校准 witness 残差为限。
- 本报告未操作任何真实气路/器材；未提交 git commit（如需入库请另行指示；当前仅新增未跟踪目录 `work/` 与根目录两份交接 md）。
- 未发现缺失的必要实表/时钟/原门影响**采用链**；唯一缺证项是 hold-23/hold-63 的 tap-2 check 档（已按规则改用同板组合格回件 hold-21/hold-61 并标注）。
