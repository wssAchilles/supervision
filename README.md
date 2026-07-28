<h1 align="center">Supervision</h1>

<p align="center">
  <strong>基于物理信息增强的交通场景智能感知引擎与 LLM 认知决策层</strong><br />
  <code>TrafficPerceptionEngine</code> · 从像素观测到物理量测，再到可审计的语言解释
</p>

<p align="center">
  <img src="docs/assets/supervision-logo-4k.png" alt="Supervision：单目交通感知、道路投影与不确定性量化 Logo" width="860" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/FastAPI-0.100%2B-009688?logo=fastapi&logoColor=white" alt="FastAPI 0.100+" />
  <img src="https://img.shields.io/badge/React-18-20232A?logo=react&logoColor=61DAFB" alt="React 18" />
  <img src="https://img.shields.io/badge/status-research%20prototype-F5A623" alt="Research prototype" />
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="#系统架构">系统架构</a> ·
  <a href="#核心算法管线">算法管线</a> ·
  <a href="docs/evidence/README.md">论文证据链</a>
</p>

## 项目概览

**Supervision** 是一个研究型全栈交通感知系统：它从单目交通视频中恢复可校准、带不确定性的物理量，并将结构化感知转化为可审计的安全报告。系统不会让 LLM 直接“猜测”速度；物理层先完成像素坐标、地面投影、状态估计与置信门控，认知层只解释通过合同校验的量测。

| 层级 | 核心能力 | 主要输出 |
|------|----------|----------|
| **几何感知** | RANSAC / PnP 标定、单应性投影、多源接触点融合 | 地面坐标与标定可信状态 |
| **状态估计** | 多目标跟踪、Kalman / IMM、透视伪影检测 | 速度、协方差、置信区间与拒绝原因 |
| **场景理解** | 人群密度、区域流量、Greenshields 交通流与安全指标 | 结构化 `FrameReport` |
| **认知报告** | 原子 Prompt、无效物理量熔断、本地规则降级 | 有证据边界的自然语言分析 |

> [!IMPORTANT]
> 本仓库是科研原型，不是生产级持续监控平台。历史代理实验中的 MAE、RMSE 与交通流拟合数字仅作研发记录，不得作为论文主结论；论文级结果必须由 `manifest.json`、数据哈希和锁定测试集共同追溯，详见 [论文证据链](docs/evidence/README.md)。

## 导航

- [系统架构](#系统架构)
- [核心算法管线](#核心算法管线)
- [LLM 认知架构](#llm-认知架构)
- [系统工程架构](#系统工程架构)
- [实验结果](#实验结果)
- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [测试与质量保障](#测试与质量保障)

---

## 系统架构

```mermaid
flowchart LR
  Video["单目交通视频"] --> Detect["YOLO 检测"]
  Detect --> Track["多目标跟踪"]
  Calibration["相机标定<br/>RANSAC / PnP"] --> Projection["像素 -> 地面坐标"]
  Track --> Projection
  Projection --> Estimate["速度 / 密度 / 流量"]
  Estimate --> Confidence["协方差传播<br/>物理置信门控"]
  Confidence --> Report["结构化 FrameReport"]
  Report --> API["FastAPI / WebSocket"]
  Report --> LLM["LLM 认知报告"]
  API --> UI["React 分析工作台"]
```

系统采用**改良型六边形架构**（端口与适配器模式）：

| 层级 | 目录 | 职责 |
|------|------|------|
| **接口层** | `interfaces/api/`, `interfaces/websocket/` | HTTP/WebSocket 路由、请求/响应 Schema |
| **应用层** | `application/services/`, `application/usecases/` | 编排、状态管理、上下文组装 |
| **领域层** | `domain/speed/`, `domain/calibration/` 等 | 数学模型，与 Web、数据库和外部服务解耦 |
| **基础设施层** | `infrastructure/cv/`, `infrastructure/llm/` | OpenCV、YOLO、LLM 适配器、视频 I/O |
| **共享层** | `shared/configs/`, `shared/exceptions/` | 配置、类型化异常、响应封装 |

**领域层不依赖 Web、数据库或外部服务**，核心数学模块可在无 GPU 和无 LLM 服务的条件下独立测试。

---

## 核心算法管线

### 1. 相机标定

**问题定义。** 给定一组已知像素坐标 (u_i, v_i) 和对应世界地面坐标 (X_i, Y_i) 的控制点，求解 3x3 单应性矩阵 **H**，使得：

```
[X]       [u]
[Y] = H * [v]       (X, Y) = (X/w, Y/w)
[w]       [1]
```

#### 1.1 带归一化的直接线性变换（DLT）

采用 **Hartley 归一化 DLT** 算法。对 N >= 4 组点对应，构造 2N x 9 的系数矩阵 **A**，通过 SVD 分解求解齐次方程组 **A** * **h** = **0**（**h** 为 **H** 展开后的 9 维向量）。归一化将两组点集平移至质心并缩放至均距 sqrt(2)，消除数量级差异：

```
H = T_world^{-1} * H_normalized * T_pixel
```

#### 1.2 RANSAC 鲁棒估计

为处理控制点中的离群值，将 DLT 嵌入 **RANSAC** 循环：随机采样 4 点求解候选 **H**，计算所有点的重投影误差，选取内点数最多且 RMSE 最小的模型（阈值：0.5 像素，最大迭代：300 次）。

#### 1.3 非线性精化

通过 **Levenberg-Marquardt 优化**对 8 个自由度进行精化，采用 Huber 鲁棒损失函数（f_scale = 0.5）。引入验证集线段作为正则化项（权重 0.7）防止过拟合。

#### 1.4 双向误差评估

分别计算两个方向的映射质量：
- **像素 -> 世界 RMSE**（单位：米）：量化实际定位精度
- **世界 -> 像素 RMSE**（单位：像素）：量化视觉重投影精度

质量分级：`excellent`（RMSE <= 0.5m）、`usable`（<= 2.0m）、`unstable`（> 2.0m）。

#### 1.5 针孔几何审计

对 **H** 进行物理可行性分解。给定相机内参矩阵 **K**：

```
K^{-1} * H = [h1 | h2 | h3]
```

验证正交性（|h1_hat . h2_hat| < epsilon）和尺度一致性（||h1|| - ||h2||| < epsilon）。此外，在 25 个采样点处计算**局部雅可比矩阵** J = d(X,Y)/d(u,v)，通过 SVD 提取最大奇异值（畸变因子）和条件数。

#### 1.6 多源候选竞争机制

三条标定路径并行竞争：**手动标注**、**3D 车辆 PnP**（利用已知车辆尺寸通过 cv2.solvePnPRansac 求解）、**自动消失点估计**。加权 6 指标评分系统选出最优候选，手动基线需被超越 20% 才允许切换。

#### 1.7 3D 车辆先验 PnP

利用车辆已知三维尺寸（长/宽/高）与二维检测框，通过 `cv2.solvePnPRansac` 求解相机外参，再推导地平面单应性矩阵：

```
H = K * [r1 | r2 | t]
```

其中 r1、r2 为旋转矩阵的前两列。对于仅使用边界框的弱可观测场景，通过 Levenberg-Marquardt 优化 8 个参数（fx, fy, cx, cy, height, pitch, yaw, depth_scale），最小化投影三维包围体包络与检测框的残差。

#### 1.8 BEV 置信度图

将鸟瞰图划分为 8x6 网格，每个单元计算局部缩放因子和位置不确定性 sigma，划分为 **trusted**（可信）/ **caution**（注意）/ **rejected**（拒绝）三级风险，提供空间分辨的标定质量评估。

---

### 2. 自动标定

在无手动控制点的条件下，系统通过**几何线段分析**实现无监督标定：

1. **线段检测**：Hough 变换提取道路边缘、车道线和线束。
2. **消失点估计**：对每对平行线候选求交点（标准线-线交点公式），返回最多 3 个消失点。
3. **梯形单应性构建**：选取最左和最右外侧道路边界线，取底端和顶端 4 个点映射到世界矩形，通过 RANSAC DLT 求解 **H**。
4. **置信度分段累积**：线段检测（+0.25）、消失点（+0.25）、尺度先验（+0.20）、H 提案（+0.10），上限 0.70。当自动置信度 < 0.75 且存在手动标定时，自动降级为手动预设。

---

### 3. 基于单应性变换的视图映射

`ViewTransformer` 将像素观测转换为世界坐标，并携带**解析不确定性传播**：

```
Sigma_world = J * Sigma_pixel * J^T
```

其中 **J** 为观测点处单应性映射的 2x2 雅可比矩阵。这使得每个观测具有反映局部几何畸变的不确定性预算（例如：靠近消失点处不确定性更高，近场处更低）。

---

### 4. 多目标跟踪

#### 4.1 两阶段匈牙利关联

跟踪模块采用**两阶段全局最优关联**策略：

**代价矩阵构建：**

```
C_ij = 0.45 * (1 - IoU_ij) + 0.25 * (d_center / d_max) + 0.15 * Delta_size + 0.10 * (1 - conf_j)
```

**第一阶段**：高置信度检测（conf >= 0.45）通过匈牙利算法（`scipy.optimize.linear_sum_assignment`）进行全局最优匹配。

**第二阶段**（"救援匹配"）：剩余低置信度检测（0.15 <= conf < 0.45）与未匹配轨迹关联，代价阈值放宽 0.12，显著减少遮挡场景下的漏检。

#### 4.2 轨迹片段重关联

对于长时间遮挡导致断裂的轨迹，执行**后处理轨迹重关联**，使用 BEV 运动学预测：

```
S_relink = 0.48 * (1 - e_pos/e_max) + 0.24 * S_dir + 0.18 * (1 - Delta_v/25) + 0.10 * S_lane
```

其中 S_dir = (cos(theta) + 1)/2 为速度余弦相似度，S_lane 编码航向角和车道 ID 一致性。该机制实现了跨断点的身份恢复，对遮挡导致的轨迹中断具有鲁棒性。

#### 4.3 跟踪完整性监控器

在跟踪输出和速度估计之间插入**完整性监控层**，通过四个异常维度检测 ID 切换：

| 维度 | 度量指标 | 风险权重 |
|------|---------|---------|
| 类别突变 | 连续帧间类别改变 | 0.9 |
| 边界框不连续 | 尺寸比 > 4x、宽高比差 > 1.5、中心偏移 > 3x bbox | 0.8 |
| BEV 预测残差 | 卡尔曼预测位置 vs. 观测位置 | 0.7 |
| 隐式速度跳变 | 瞬时速度 > 180 km/h | 0.95 |

检测到异常后触发**帧冻结**机制，防止被污染的速度估计向下游传播。

---

### 5. 运动感知类别路由

区别于对所有目标类型使用统一参数的方法，系统定义**六种运动类别**并配备物理信息先验：

| 类别 | 类别 ID | 最大速度 | 最大加速度 | 过程噪声 | 回归窗口 | 最小轨迹帧数 |
|------|--------|---------|-----------|---------|---------|------------|
| 轿车 | 2 | 120 km/h | 7.0 m/s^2 | 0.05 | 0.9 s | 5 帧 |
| 卡车/公交 | 5, 7 | 90 km/h | 3.5 m/s^2 | 0.05 | 1.2 s | 6 帧 |
| 摩托车 | 3 | 90 km/h | 8.0 m/s^2 | 0.50 | 0.9 s | 5 帧 |
| 自行车 | 1 | 35 km/h | 5.0 m/s^2 | 0.50 | 1.0 s | 6 帧 |
| 行人 | 0 | 18 km/h | 4.0 m/s^2 | 4.00 | 1.2 s | 8 帧 |
| 静态基础设施 | 9, 10, 11 | 0 | 0 | 0 | — | — |

这些先验被**注入卡尔曼滤波器**，作为类别特定的过程噪声矩阵、速度门控阈值和回归窗口长度，确保行人的速度估计与车辆的速度估计使用根本不同的动力学假设。

---

### 6. 速度估计

速度估计管线由**两个并行分支**运作，在输出端进行融合：

#### 6.1 卡尔曼滤波分支

**匀速模型（CV）**：状态向量 x = [x, y, vx, vy]^T

```
F_CV = [[I_2,  dt*I_2],
        [0,    I_2    ]]
```

过程噪声 **Q** 遵循离散白噪声加速度模型，包含 dt^2、dt^3、dt^4 项。

**匀加速模型（CA）**：扩展状态 x = [x, y, vx, vy, ax, ay]^T，用于捕捉制动/加速行为。

**混合更新：**

```
v_blended = (1 - alpha) * v_Kalman + alpha * v_measured
alpha = min(0.95, q / (q + 1))
```

其中 q 为过程噪声幅值。

**自适应测量噪声**：基于归一化新息序列（NIS）的 EWMA 平滑：

```
NIS_ewma(t) = 0.85 * NIS_ewma(t-1) + 0.15 * NIS(t)
scale_factor = clip(NIS_ewma / NIS_target, [0.5, 6.0])
```

**马氏距离门控**：新息马氏距离 d^2 = epsilon^T * S^{-1} * epsilon，阈值 9.21（卡方分布，2 自由度，99% 置信水平），用于拒绝 ID 切换污染的观测。

#### 6.2 鲁棒回归分支

在滑动时间窗口内对世界坐标位置执行 **Huber 加权鲁棒线性回归**：

- 基础权重：w_i = conf_i / (1 + sigma_i) * w_perspective
- Huber 缩放因子：delta = 1.4826 * median(|r_i|)
- 鲁棒权重：w'_i = w_i * min(1, delta / |r_i|)

#### 6.3 分支融合

当回归与卡尔曼估计的**方向角差 < 35 度**且**速度差 < 45%** 时，以 **55:45** 权重进行融合。该双分支设计兼具短期抖动鲁棒性（卡尔曼优势）和长期漂移鲁棒性（回归优势）。

#### 6.4 交互多模型（IMM）估计器

轻量级 IMM 估计器维护四种运动模式概率：

```
P(CV)   = 1 / (1 + |a|)
P(CA)   = min(|a| / 3, 1)
P(stop) = (1 / (1 + v)) * [v < 1 ? 3 : 1]
P(turn) = min(turn_rate / 1.5, 1)
```

实现了无显式机动检测逻辑的自动模式切换。

---

### 7. 卡尔曼滤波与状态估计

滤波子系统提供两种互补实现：

| 滤波器 | 状态维度 | 使用场景 | 核心特性 |
|--------|---------|---------|---------|
| `KalmanFilter2D` | 4（x, y, vx, vy） | 通用跟踪 | 混合速度更新 |
| `ConstantAccelerationKalmanFilter2D` | 6（+ax, ay） | 制动/加速场景 | 捕捉二阶动力学 |

两种滤波器均使用由 `MotionRouter` 定制的**各向异性过程噪声**，确保行人滤波器与车辆滤波器具有根本不同的噪声特性。

---

### 8. 不确定性量化

每个速度估计都携带一个**传播不确定性**，可从像素级噪声沿整个管线追溯：

```
effective_error = sqrt(scaled_rmse^2 + residual^2 + calibration_error^2 + scale_error^2)

confidence = (1 / (1 + relative_error)) * det_factor * meas_factor * age_factor * cap_factor
```

**后验分析**通过蒙特卡洛采样（200 样本）实现：

```
v_samples = max(0,
    v_nominal
    + N(0, sigma_scale)
    + N(0, sigma_pixel)
    + N(0, sigma_speed)
    + N(0, sigma_time)
    + N(0, sigma_tracking)
    + N(0, sigma_H)
)
```

这产生完整的后验分布，包含 p05、p50、p95 置信区间，使下游消费者能够基于风险做出决策，而非仅依赖点估计。

---

### 9. 透视伪影检测

两个创新检测器解决**远场速度系统性高估**问题——单目测速中一个普遍但此前被忽视的失效模式：

#### 9.1 透视速度膨胀检测器

检测因透视缩放导致远场物体看似移动更快的场景：

- **速度-尺度相关性**：corr(v, s_scale) > 0.65 表示存在膨胀
- **远/近速度比**：v_far / v_near > 2.0 标记系统性偏差
- 检测到膨胀后触发速度校正和置信度惩罚

#### 9.2 行人尺度漂移分析器

利用远场行人场景中边界框高度倒数与表观速度之间的反比关系：

- **相关性检验**：corr(v, 1/h_bbox)——高相关性表明存在尺度驱动的速度伪影
- **姿态一致性**：头部-脚踝姿态关键点与边界框边界的对齐评分
- 这是标准单目测速管线中**未见的独特贡献**

---

### 10. 物理置信度模型

每个速度估计都伴随一个**五维乘性置信度评分**：

```
Confidence = f_calibration * f_contact * f_tracking * f_occlusion * f_dynamics
```

| 维度 | 输入信号 | 清洁区间 | 退化区间 |
|------|---------|---------|---------|
| 标定 | RMSE、条件数 | RMSE < 0.5m | RMSE > 2.0m |
| 接触 | 多源一致性 | 一致性 < 2px | 偏差 > 10px |
| 跟踪 | 轨迹年龄、ID 稳定性 | 年龄 > 15 帧 | 近期 ID 切换 |
| 遮挡 | 可见率 | > 80% 可见 | < 40% 可见 |
| 动力学 | 物理一致性 | 速度在先验范围内 | 超出类别最大速度 |

每个维度通过**斜坡函数**从清洁到退化区间映射，提供平滑降级而非二值阈值。

额外的**经验校准层**通过代理标签回归，累加位置不确定性、尺度因子、残差和测量不确定性等惩罚项——修正原始模型的系统性过度置信。

---

### 11. 人群密度估计

人群密度模块采用**双模式自适应策略**：

**模式 1——直接计数**（计数 < 阈值 T = 30）：

```
rho = N_visible / A_ROI
```

**模式 2——核密度估计**（计数 >= T）：

```
rho(x, y) = SUM_i [ (1 / (2*pi*b^2)) * exp(-((x-xi)^2 + (y-yi)^2) / (2*b^2)) ]
```

其中 b = 1.5m 为带宽。积分计数接收**遮挡修正**：

```
N_corrected = max(N_direct, N_integrated * min(1.8, 1.0 + 0.35*P_count + 0.15*P_density))
```

| 密度（人/m^2） | 等级 |
|----------------|------|
| >= 2.5 | 临界（critical） |
| >= 1.2 | 拥挤（crowded） |
| >= 0.35 | 繁忙（busy） |
| < 0.35 | 正常（normal） |

---

### 12. 交通流分析

交通状态估计遵循 **Greenshields 速度-密度模型**：

```
v = v_f * (1 - k / k_j)
```

其中 v_f 为自由流速度（默认 80 km/h），k_j 为阻塞密度（默认 120 veh/km）。推导参数：

```
k = N / (L / 1000)       [veh/km]
q = (N / T) * 3600       [veh/h]
```

拥堵分类基于密度比 k/k_j 和速度比 v/v_f 的双指标决策矩阵：

| 状态 | 密度比 | 速度比 |
|------|--------|--------|
| 自由流 | < 0.25 | >= 0.65 |
| 稳定流 | 0.25 - 0.65 | 0.35 - 0.65 |
| 临界流 | 0.35 - 0.65 | 0.35 - 0.65 |
| 拥堵流 | >= 0.65 | < 0.35 |

模型明确标注其理论依据（Greenshields + LWR 守恒律），增强了可解释性。

---

## LLM 认知架构

### 感知-认知边界

系统的一个基本原则是**感知与认知的严格分离**：

- **CV 管线**（感知）：负责*测量*——将像素转化为带不确定性的物理量。
- **LLM 层**（认知）：负责*解读*——将结构化测量转化为人类可读的安全评估。

两者通过**结构化 JSON 契约**（`FrameReport`）通信，每帧包含 80+ 字段：带速度/不确定性/置信度的活跃轨迹、标定诊断、交通流状态、分区人数统计和安全指标。

### 原子化 Prompt 编排

Prompt 系统采用**三维原子积木组合**架构：

| 原子块 | 触发条件 | 内容 |
|--------|---------|------|
| `spatial_context` | 位置标签（如"学校"、"医院"） | 安全阈值、空间语义 |
| `temporal_context` | 时间/天气标签（如"雨夜"、"高峰"） | 时间风险修正因子 |
| `error_model_context` | 环境标签 | 噪声放大因子、退化规则 |

运行时，`PromptAssembler.build_messages()` 根据检测到的场景标签，通过**三层架构**选择和组合原子块：

1. **系统 Prompt**：感知白皮书（数据溯源）、人性化解释规则（10 条映射规则）、HCI 格式化契约（Markdown 结构）和认知边界。
2. **动态上下文**：`DynamicContextAssembler` 将 `FrameReport` 重组为五个语义域：`scene`（场景）、`physical_state`（物理状态）、`motion_routes`（运动路由）、`risk_signals`（风险信号）、`decision_constraints`（决策约束）。
3. **原子积木**：运行时选定的上下文片段注入用户 Prompt 模板。

系统 Prompt 包含四层约束：
- **感知白皮书**：告知 LLM 数据来源于物理建模（单应性变换、卡尔曼滤波），而非像素统计。
- **人性化解释规则**：10 条映射规则，要求 LLM 将字段名翻译为普通人能理解的含义。
- **HCI 格式化契约**：强制 Markdown 输出，包含 `## 感知摘要`、`## 风险评估与预警`（表格）、`## 决策建议`（有序列表）。
- **认知边界**：明确要求 LLM 区分"观测事实"、"风险推理"和"干预建议"三个层次，并对 JSON 不支持的结论标注证据不足。

### 认知熔断器

当 `calibration_trusted = false` 时，系统执行**硬约束级联**：

1. **CV 侧**：`suppress_measurement()` 从 `FrameReport` 中移除所有速度输出。
2. **LLM 侧**：`_clear_motion_measurements()` 在 Prompt 组装前将所有运动测量值置空。
3. **报告侧**：LLM 被指示仅输出风险预警，不输出速度结论。

这确保了 LLM **永远不会对不存在的测量产生确定性幻觉**——这是将认知谦逊工程化到 LLM 应用中的罕见实践。

### 优雅降级

两层降级机制保障系统可用性：

| 故障场景 | 降级策略 |
|---------|---------|
| LLM 提供商不可用 | 规则化 Markdown 报告生成 |
| 标定不可信 | 抑制速度结论，仅输出预警 |

---

## 系统工程架构

### 技术栈

| 组件 | 技术 | 版本 |
|------|------|------|
| 后端框架 | FastAPI + Uvicorn | 0.100+ |
| 检测模型 | YOLOv11n（Ultralytics） | — |
| 跟踪 | ByteTrack（通过 `supervision` 库） | — |
| 光流 | 金字塔 Lucas-Kanade（OpenCV） | — |
| 姿态估计 | YOLO Pose（脚踝接触点） | — |
| 相机标定 | OpenCV + SciPy | — |
| LLM 集成 | OpenAI Responses API + 本地规则降级 | — |
| 前端 | React 18 + TypeScript 5.7 + Vite 6 | — |
| UI 框架 | Tailwind CSS 4.3 | — |
| 可视化 | ECharts 6 + SVG / Canvas | — |
| 动画 | Anime.js 4.4 | — |

### 核心设计模式

- **依赖注入**：通过 `FastAPI app.state` 传递应用级单例，通过构造器注入实现领域服务替换。
- **基于 Protocol 的接口隔离**：`DetectorProtocol`、`TrackingCountingAdapterProtocol` 支持测试时无 GPU 替换。
- **类型化异常层次**：`TrafficPerceptionError` -> `CVEngineError` / `CalibrationError` / `LLMError` / ... 带结构化错误码。
- **统一响应封装**：所有 API 返回 `ResponseWrapper[T]`，统一 `{success, data, error}` 信封结构。
- **坐标空间契约**：严格追踪四种坐标空间（原始畸变 / 去畸变 / 归一化 / 世界），自动检测空间不匹配。

### 主要 API 端点

启动服务后可在 [`http://localhost:8000/docs`](http://localhost:8000/docs) 查看由 FastAPI 生成的完整交互式接口文档；下表只列常用入口。

| 方法 | 端点 | 描述 |
|------|------|------|
| `GET` | `/api/health` | 系统健康检查 |
| `POST` | `/api/video/upload` | 上传视频 |
| `POST` | `/api/video/process` | 启动视频处理 |
| `GET` | `/api/video/status/{task_id}` | 查询处理状态 |
| `GET` | `/api/video/samples` | 列出示例视频 |
| `GET` | `/api/stats/realtime` | 实时帧统计 |
| `GET` | `/api/stats/history` | 历史分析数据 |
| `GET/PUT` | `/api/zones` | 区域配置 CRUD |
| `GET` | `/api/calibration/presets` | 列出标定预设 |
| `GET/PUT` | `/api/calibration/preset` | 标定预设管理 |
| `POST` | `/api/ai/report` | 生成 LLM 安全报告 |

### 前端亮点

- **SVG 交互式可视化**：检测框、轨迹和速度标签作为 SVG 叠加层渲染在 HTML5 视频元素上。
- **单应性网格可视化**：Canvas 2D API 绘制标定网格叠加（仅当 `calibration_trusted = true` 时显示）。
- **AI 报告打字机效果**：Markdown 渲染的 LLM 报告以 18ms 间隔逐字符流式展示。
- **占用图**：纯 SVG 鸟瞰图，显示 3 条车道 + 人行横道，基于真实地面坐标的椭圆热力带。
- **纯 Hooks 状态管理**：无 Redux/Zustand——所有状态通过自定义 React Hooks 管理（`useRealtimeStats`、`useAIReport`、`useVideoTask`）。

---

## 实验结果

### 合成基准测试

合成基准注入受控退化因子，在已知真值速度条件下进行评估：

| 退化因子 | 测试范围 |
|---------|---------|
| 像素噪声 sigma | 0, 0.2, 0.5, 1.0 px |
| 尺度偏差 | -15%, 0, +15% |
| 丢帧率 | 0%, 15%, 35% |
| ID 切换长度 | 0, 2, 5 帧 |
| 随机种子 | 3, 7, 11 |

评估指标：RMSE、MAE、有效估计覆盖率、不确定性均值、速度跳变 P95、拒绝率、远近速度比、速度-尺度相关性、行人尺度漂移计数。

### 真实视频管线回归

四个"黄金"视频片段覆盖不同交通场景：

| 片段 | 场景 | 分辨率 | 标定 RMSE | 尺度不确定性 |
|------|------|--------|----------|-------------|
| 026 | 宽幅信号灯交叉口 | 1080p | 0.35 px | 9% |
| 042 | 红灯路口 | 1080p | 0.28 px | 12% |
| 054 | 高视角行人场景 | 720p | 0.31 px | 10% |
| 058 | 密集 4K 城市交通 | 4K | 0.22 px | 10% |

这些片段用于标定和端到端管线回归，不含独立雷达、GPS、LiDAR 或光电门速度真值，因此不用于声明测速精度。

### 历史代理消融（不可作为论文主结果）

下表是证据链建立前的历史代理结果，仅保留为研发记录；正式消融必须由四个固定 experiment profile 在相同观测缓存和独立真值上重新生成。

| 配置 | MAE (km/h) | RMSE (km/h) | 速度标准差 (km/h) |
|------|------------|-------------|-------------------|
| 仅最小二乘回归 | 3.78 | 4.91 | 4.23 |
| + 卡尔曼滤波 | 2.45 | 3.12 | 1.56 |
| + 鲁棒回归融合 | 2.01 | 2.68 | 1.56 |
| **完整管线**（全部组件） | **1.78** | **2.31** | **1.56** |

**关键发现：**
- 完整管线实现 **MAE 降低 53%**
- 卡尔曼滤波将速度标准差从 4.23 降至 1.56 km/h
- 加速度 RMS 从 2.87 降至 0.92 m/s^2

### 历史交通流代理结果（不可作为论文主结果）

| 指标 | 数值 |
|------|------|
| Greenshields R^2 | 0.82 - 0.91 |
| 自由流分类准确率 | 94.4% |
| 稳定流分类准确率 | 88.8% |
| 临界流分类准确率 | 82.1% |
| 拥堵流分类准确率 | 91.1% |

---

## 快速开始

### 环境要求

- Python 3.11+
- Node.js 18+
- [uv](https://docs.astral.sh/uv/)
- （可选）支持 CUDA 的 GPU，用于加速 YOLO 推理

### 安装

```bash
# 克隆仓库
git clone https://github.com/wssAchilles/supervision.git
cd supervision

# 创建虚拟环境并安装全部 Python 依赖
uv sync --all-extras --frozen

# 按锁文件安装前端依赖
npm --prefix frontend ci

# 配置环境变量
cp .env.example .env
# 编辑 .env，填入 LLM API 密钥（可选——系统可在无 LLM 条件下运行）
```

`.env.example` 默认使用 Apple Silicon 的 `mps` 设备；其他平台请将 `YOLO_DEVICE` 改为 `cpu` 或可用的 CUDA 设备。

### 启动

```bash
# 同时启动后端和前端
./start-dev.sh

# 后端: http://localhost:8000
# API 文档: http://localhost:8000/docs
# 前端: http://localhost:4173
```

### 运行测试

```bash
# 运行完整测试集
make test

# 依次运行 lint、类型检查、测试和 demo
make verify
```

---

## 项目结构

```
supervision/
├── backend/
│   ├── domain/                    # 纯数学模型（零外部依赖）
│   │   ├── speed/                 # 速度估计：卡尔曼、IMM、不确定性、透视守卫
│   │   ├── calibration/           # 相机标定：RANSAC、PnP、BEV 置信度、蒙特卡洛
│   │   ├── auto_calibration/      # 自动标定：消失点、线段几何
│   │   ├── tracking/              # 跟踪：匈牙利关联、完整性监控、重关联
│   │   ├── motion/                # 运动路由：类别感知物理先验
│   │   ├── crowd_density/         # 人群密度：核密度估计 + 遮挡修正
│   │   ├── traffic_flow/          # 交通流：Greenshields 模型、拥堵分级
│   │   ├── zones/                 # 区域穿越：有符号侧判断 + 线段交叉检测
│   │   ├── detection/             # 检测接口：YOLO 封装，支持依赖注入
│   │   └── reports/               # 帧报告：结构化 JSON 输出
│   ├── infrastructure/            # 外部适配器
│   │   ├── cv/                    # 视频处理器、光流、姿态、渲染器
│   │   ├── llm/                   # LLM 提供商、服务、解析器、提示词
│   │   │   ├── prompts/           # 系统/分析/原子块提示词
│   │   │   ├── providers/         # OpenAI 提供商实现
│   │   │   └── services/          # LLM 编排服务
│   │   ├── cognition/             # 认知 Prompt 组装、原子块
│   │   │   └── prompts/atomic_blocks/  # 空间、时间、误差模型上下文
│   │   ├── database/              # （第三阶段延期）
│   │   └── websocket/             # （第三阶段延期）
│   ├── application/               # 用例与编排
│   │   ├── services/              # 上下文组装器、报告生成器
│   │   ├── usecases/              # 处理视频、生成报告
│   │   └── orchestrators/         # 多步编排
│   ├── interfaces/                # 入口层
│   │   ├── api/                   # FastAPI 路由 + Pydantic Schema
│   │   └── websocket/             # WebSocket 端点
│   ├── shared/                    # 配置、异常、响应封装
│   ├── scripts/                   # 基准测试、标定工具、分析脚本
│   └── tests/                     # 单元测试 + 集成测试 + 端到端测试
├── frontend/
│   └── src/
│       ├── components/
│       │   ├── video/             # VideoPanel：SVG 叠加、单应性网格
│       │   ├── charts/            # FlowChart：SVG 交通可视化
│       │   ├── ai/                # LLMReportViewer：Markdown + 打字机效果
│       │   ├── cards/             # MetricTile：实时指标卡片
│       │   ├── zone/              # 区域配置 UI
│       │   └── layout/            # 应用外壳、导航
│       ├── hooks/                 # useRealtimeStats、useAIReport、useVideoTask
│       ├── api/                   # 带类型响应的 API 客户端
│       ├── stores/                # （通过 Hooks 管理状态，无外部 Store）
│       ├── types/                 # TypeScript 类型定义
│       └── utils/                 # 格式化器、常量
├── docs/
│   ├── assets/                    # README 品牌图与文档资源
│   ├── contracts/                 # API 接口契约
│   ├── defense/                   # 数学模型文档
│   └── 报告/                      # 学术论文（LaTeX）
├── data/
│   ├── tests/                     # 29 段策展视频（716 MB）+ Zenodo 样本
│   └── outputs/                   # 分析输出
├── yolo11n.pt                     # YOLOv11 nano 权重
├── Makefile                       # 开发命令
├── pyproject.toml                 # Python 项目配置
└── start-dev.sh                   # 并发开发服务器启动脚本
```

---

## 测试与质量保障

### 测试覆盖

测试覆盖从纯数学领域模型到 API、视频管线和证据门禁的关键路径：

| 模块 | 测试文件 | 验证内容 |
|------|---------|---------|
| 卡尔曼滤波 | `test_kalman_speed.py`、`test_kalman_covariance_noise.py` | 匀速收敛、各向异性协方差、静态目标稳定性 |
| 相机标定 | `test_calibration_monte_carlo.py`、`test_calibration_sensitivity.py` | 蒙特卡洛可复现性、扰动-不确定性单调性 |
| BEV 置信度 | `test_bev_confidence_map.py` | 多边形内外判定、高尺度尾部拒绝 |
| 接触点融合 | `test_contact_point_fusion.py` | 高置信源主导、离群值剔除、禁用源隔离 |
| 地面接触修正 | `test_ground_contact_correction.py` | 边界框底部抖动抑制、纵向运动响应性 |
| IMM 估计器 | `test_imm_speed.py` | 匀速/静止模式识别 |
| 自适应噪声 | `test_speed_adaptive_noise_integration.py` | NIS 稳定/异常响应、离群值跳过、下限约束 |
| 人群密度 | `test_crowd_density.py` | 可见 ROI 面积归一化 |
| 黄金验收审计 | `test_golden_calibration_audit.py` | 四片段全通过判定、不可信片段拒绝 |
| 跟踪完整性 | `test_tracking_integrity.py` | 类别突变、边界框跳变、速度尖峰检测 |

### 科学验证方法论

项目采用三层验证方法：

1. **合成数据验证**（控制变量）：`SyntheticSpeedBenchmarkRunner` + `SyntheticSpeedSweepRunner` 提供可复现的真值基准，系统性注入像素噪声、尺度偏差、丢帧和 ID 切换等退化因素。
2. **真实视频回归**（端到端）：四个黄金视频片段覆盖信号灯交叉口、行人区和密集城市交通场景，只验证管线稳定性和标定 QA。
3. **独立真值验证**（论文证据）：BrnoCompSpeed 按地点隔离开发、验证和测试集，执行真值事件匹配、四组消融、不确定性校准和跨视角分层评估。

每个速度估计携带**完整不确定性溯源**：像素噪声 -> 雅可比传播 -> 单应性不确定性 -> 卡尔曼协方差 -> 后验置信区间。这种数学可追溯性使每一层级都能做出基于风险的决策。

### 数据资产

| 资产 | 描述 |
|------|------|
| 黄金片段（026/042/054/058） | 标定验证的参考视频，覆盖 4 类场景 |
| 策展测试集 | 29 段视频，720p-4K，25-30 FPS，4 类场景（716 MB） |
| Zenodo 交通样本 | 3 段学术数据集原始视频 |
| 标定预设 | 逐视频单应性矩阵和质量元数据（JSON） |

---

## 许可证

仓库当前未声明开源许可证。除非另有书面授权，请勿假定可以复制、修改或分发本项目代码与资产。

---

## 致谢

本项目基于以下开源项目构建：
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) — 目标检测
- [Roboflow Supervision](https://github.com/roboflow/supervision) — 跟踪工具
- [OpenCV](https://opencv.org/) — 计算机视觉基础库
- [FastAPI](https://fastapi.tiangolo.com/) — 后端框架

---

<div align="center">

**Supervision** — *从像素到物理，从物理到语言*

</div>
