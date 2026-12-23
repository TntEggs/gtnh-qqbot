# GTNH 常见黑话与缩写速查

> 适用版本：GTNH 2.9.x（以 2.9.0b2 为主）。
>
> 说明：
> - “缩写”列优先采用 Wiki / 社区固定写法；中文列给常见叫法，不保证是官方译名。
> - 同一缩写在不同的机器、模组、服务器语境下可能指不同东西，见第 9 节“易混缩写”。
> - “大 X”是中文社区对多方块版本的常见叫法，不是每台机器都有唯一固定绰号。
> - 本表覆盖常见项，不是穷举；服务器私有黑话、主播梗和临时叫法不在范围内。

## 1. 整合包与模组

| 缩写 | 全称 | 中文 / 说明 |
| --- | --- | --- |
| GTNH | GregTech: New Horizons | 格雷科技：新视野，本整合包 |
| GT | GregTech | 格雷科技 |
| NH | New Horizons | 常与 GT 连用 |
| GT5U | GregTech 5 Unofficial | GTNH 的格雷基底 |
| GT6 | GregTech 6 | 非 GTNH 本体，注意别混 |
| GT++ / GTpp | GTPlusPlus | 重要扩展，大量工业多方块来自它 |
| TT | TecTech | 扩展，终局机器相关 |
| BW | Bartworks | 扩展 |
| NEI | Not Enough Items | GTNH 的配方查询器，不是 JEI |
| JEI | Just Enough Items | 现代整合包常用；GTNH 不以它为主 |
| BQ | BetterQuesting | 任务书系统 |
| AE2 | Applied Energistics 2 | 应用能源 2 |
| ME | Matter Energy | AE2 网络前缀，如 ME 网络、ME 终端 |
| IC2 | IndustrialCraft 2 | 工业时代 2 |
| TC4 | Thaumcraft 4 | 神秘时代 4 |
| BM | Blood Magic | 血魔法；与“束流反射镜”缩写冲突 |
| AM2 | Ars Magica 2 | 魔法艺术 2 |
| RC | Railcraft | 铁路 |
| GC | Galacticraft | 星系 / 太空体系 |
| GS | GalaxySpace | 星系空间扩展 |
| Forestry | Forestry | 林业，蜜蜂与树木 |
| EIO | Ender IO | 末影接口 |
| TiC | Tinkers' Construct | 匠魂 |
| BC | BuildCraft | 建筑；与“束流合成器”缩写冲突 |
| Waila | What Am I Looking At | 顶部方块信息显示 |
| HUD | Heads-Up Display | 屏幕叠加信息 |
| GUI | Graphical User Interface | 机器界面 |
| TPS | Ticks Per Second | 服务器 tick 速率 |
| FPS | Frames Per Second | 帧率 |

## 2. 电压等级

| 缩写 | 英文 | 社区叫法 | EU/t |
| --- | --- | --- | --- |
| ULV | Ultra Low Voltage | 极低压 | 8 |
| LV | Low Voltage | 低压 | 32 |
| MV | Medium Voltage | 中压 | 128 |
| HV | High Voltage | 高压 | 512 |
| EV | Extreme Voltage | 超高压 | 2,048 |
| IV | Insane Voltage | 极高压 | 8,192 |
| LuV | Ludicrous Voltage | 通常直接读 LuV | 32,768 |
| ZPM | Zero Point Module | 零点模块 | 131,072 |
| UV | Ultimate Voltage | 极限电压 | 524,288 |
| UHV | Highly Ultimate Voltage | 通常直接读 UHV | 2,097,152 |
| UEV | Extremely Ultimate Voltage | 通常直接读 UEV | 8,388,608 |
| UIV | Insanely Ultimate Voltage | 通常直接读 UIV | 33,554,432 |
| UMV | Mega Ultimate Voltage | 通常直接读 UMV | 134,217,728 |
| UXV | Extended Mega Ultimate Voltage | 通常直接读 UXV | 536,870,912 |
| MAX | Maximum Voltage | 最高电压 | 2,147,483,648 |

> GTNH 2.9 的电压档位是 0–14 共 15 级，`UMV` 在 `UIV` 与 `UXV` 之间。
> 部分旧版 GT 资料会写 `OpV`，但当前 GTNH 数据用的是 `UMV / UXV`，不要混用。

## 3. 电力与机器机制

| 术语 | 说明 |
| --- | --- |
| 超频 / OC | Overclock，用更高电压换更短加工时间，功率通常按等级上升 |
| 无损超频 | 特定机器或机制下不按常规增加能耗的超频 |
| 完美超频 | 特定机器可做到的无损 / 最优超频，如吸热冰箱 T2 |
| 并行 / parallel | 一次处理多份配方 |
| 并行数 | 机器可同时处理的配方数量上限 |
| 多安培 / multi-amp | 能源仓支持多安培输入 |
| 激光仓 / laser hatch | 高功率激光能源仓，很多机器受玻璃等级限制 |
| 线损 / cable loss | 线缆输电损耗 |
| 变压 / transformer | 升压或降压 |
| 电网 / power grid | 发电、储电、输电的整体 |
| 污染 / pollution | GTNH 机器运行产生的污染机制 |
| 消声仓 / muffler hatch | 降低污染 / 噪声相关输出 |
| 维护 / maintenance | 多方块维护问题与维护仓 |
| 结构成型 / form | 多方块结构正确搭建后成型 |
| 控制器 / controller | 多方块主方块 |
| 全息投影 / hologram | 显示多方块结构投影 |
| 蓝图 / blueprint | 结构或建筑蓝图 |
| 跳科技 / tier skip | 跳过某个阶段直接做后面的内容 |
| 跨级 / cross-tier | 用高等级机器跑低等级配方 |
| 配方电压 | 配方要求的最低电压等级 |
| 配方时间 | 单次配方耗时 |
| 吞吐 / throughput | 单位时间处理量 |
| 批次 / batch | 一次处理的配方组 |

## 4. 多方块机器

### 4.1 冶炼、金属与部件

| 缩写 | 英文 | 中文 / 社区叫法 |
| --- | --- | --- |
| EBF | Electric Blast Furnace | 工业高炉、大高炉 |
| BBF | Bricked Blast Furnace | 砖高炉 |
| MEBF | Mega Electric Blast Furnace | 巨型工业高炉 |
| ABS | Alloy Blast Smelter | 合金冶炼炉 |
| MABS | Mega Alloy Blast Smelter | 巨型合金冶炼炉 |
| IAF | Industrial Arc Furnace | 工业电弧炉 |
| ISH | Industrial Sledgehammer | 工业锻造锤 |
| IFP | Industrial Forming Press | 工业卷板机 |
| IEM | Industrial Extrusion Machine | 工业压模机 |
| IWF | Industrial Wire Factory | 工业线缆机 |
| IPL | Industrial Precision Lathe | 工业精密车床 |
| ICF | Industrial Cutting Factory | 工业切割机 |
| IGM | IsaMill Grinding Machine | IsaMill 研磨机 |
| IMS | Industrial Maceration Stack | 工业粉碎机 |
| OWP | Ore Washing Plant | 工业洗矿厂 |
| IOF | Integrated Ore Factory | 集成矿石处理厂 |
| FCR | Flotation Cell Regulator | 工业浮选机 |

### 4.2 化工、流体与燃料

| 缩写 | 英文 | 中文 / 社区叫法 |
| --- | --- | --- |
| LCR | Large Chemical Reactor | 大型化学反应釜、大化反 |
| MCR | Mega Chemical Reactor | 巨型化学反应釜 |
| DT | Distillation Tower | 蒸馏塔、大蒸馏 |
| MDT | Mega Distillation Tower | 巨型蒸馏塔 |
| OCU | Oil Cracking Unit | 石油裂化机、大裂化 |
| MOC | Mega Oil Cracker | 巨型石油裂化机 |
| LHE | Large Heat Exchanger | 大型热交换机、大热交 |
| EHE | Extreme Heat Exchanger | 超级热交换机 |
| WWXL | Whakawhiti Wera XL | 特大热交换机 |
| LFE | Large Fluid Extractor | 大型流体提取机 |
| LEC | Large Electric Compressor | 大型电动压缩机 |
| LNE | Large Neutralization Engine | 大型中和引擎 |
| UCFE | Universal Chemical Fuel Engine | 通用化学燃料引擎 |
| NFR | Naquadah Fuel Refinery | 硅岩燃料精炼厂 |
| LNR | Large Naquadah Reactor | 大型硅岩反应堆 |
| LSB | Large Semifluid Burner | 大型半流体燃烧器 |
| WPP | Water Purification Plant | 净水厂 |

### 4.3 发电与涡轮

| 缩写 | 英文 | 中文 / 社区叫法 |
| --- | --- | --- |
| LGT | Large Gas Turbine | 大型燃气涡轮、大燃气 |
| XLGT | XL Turbo Gas Turbine | 特大燃气涡轮 |
| LST | Large Steam Turbine | 大型蒸汽涡轮、大蒸汽 |
| LST-HP | Large High Pressure Steam Turbine | 大型高压蒸汽涡轮 |
| XLHPT | XL High Pressure Steam Turbine | 特大高压蒸汽涡轮 |
| LST-SC | Supercritical Steam Turbine | 超临界蒸汽涡轮 |
| XLSCT | XL Supercritical Steam Turbine | 特大超临界蒸汽涡轮 |
| LPT | Large Plasma Turbine | 大型等离子涡轮、大等离子 |
| XLPT | XL Turbo Plasma Turbine | 特大等离子涡轮 |
| LCE | Large Combustion Engine | 大型内燃引擎、大内燃 |
| ECE | Extreme Combustion Engine | 极限内燃引擎 |
| TB | Thermal Boiler | 地热锅炉 |
| SOFC | Solid-Oxide Fuel Cell | 固体氧化物燃料电池 |

### 4.4 终局与大型设施

| 缩写 | 英文 | 中文 / 社区叫法 |
| --- | --- | --- |
| DTPF | Dimensionally Transcendent Plasma Forge | 超维度等离子锻炉 |
| TPM | Transcendent Plasma Mixer | 超维度等离子搅拌机 |
| QFT | Quantum Force Transformer | 量子操纵者 |
| EOH | Eye of Harmony | 鸿蒙之眼 |
| Gorge | Gorge | 诸神之锻炉 |
| SE | Space Elevator | 宇宙电梯 |
| SG | Stargate | 星门；也指大型蒸汽研磨机，注意歧义 |
| LHC | Large Hadron Collider | 大型强子对撞机 |
| LINAC | Linear Accelerator | 线性加速器 |
| LFTR | Liquid Fluoride Thorium Reactor | 液态氟化钍反应堆 |
| HTGR | High Temperature Gas-Cooled Reactor | 高温气冷反应堆 |
| THTR | Thorium High Temperature Reactor | 钍高温反应堆 |
| NSPP | Nuclear Salt Processing Plant | 反应堆熔盐加工厂 |
| RFPP | Reactor Fuel Processing Plant | 反应堆燃料处理厂 |
| SLAM | Shielded Lagrangian Annihilation Matrix | 屏蔽拉格朗日湮灭矩阵 |
| SSASS | Semi-Stable Antimatter Stabilization Sequencer | 半稳定反物质稳定序列器 |

### 4.5 净化单元

| 缩写 | 英文 | 中文 / 社区叫法 |
| --- | --- | --- |
| CPU | Clarifier Purification Unit | 澄清净化单元；也指 AE2 合成 CPU |
| FPU | Flocculation Purification Unit | 絮凝净化单元 |
| OPU | Ozonation Purification Unit | 臭氧净化单元 |
| NPU / PNPU | PH Neutralization Purification Unit | PH 中和净化单元 |
| DPU / RDDPU | Residual Decontaminant Degasser Purification Unit | 残留净化剂除气机净化单元 |
| ETPU / TPU | Extreme Temperature Fluctuation Purification Unit | 极端温度波动净化单元 |
| HELPU / LPU | High Energy Laser Purification Unit | 高能激光净化单元 |
| BPU | Absolute Baryonic Perfection Purification Unit | 绝对重子完美净化单元 |

### 4.6 装配、存储与自动化

| 缩写 | 英文 | 中文 / 社区叫法 |
| --- | --- | --- |
| PA | Processing Array | 处理阵列 |
| AL | Assembly Line | 装配线、大组装 |
| CAL | Circuit Assembly Line | 电路装配线 |
| CoAL | Component Assembly Line | 部件装配线、部装 |
| AAL | Advanced Assembly Line | 进阶装配线 |
| LSAA | Large Scale Auto-Assembler | 大规模自动装配机 |
| LMA | Large Molecular Assembler | 大型分子装配室 |
| LSC | Lapotronic Supercapacitor | 兰波顿超级电容库、大电容 |
| AT | Active Transformer | 有源变压器 |
| QC | Quantum Computer | 量子计算机 |
| RS | Research Station | 研究站；也指 Refined Storage |
| AWD | Amazon Warehousing Depot | 亚马逊仓库 |
| MMQU | Matter Manipulator Quantum Uplink | 物质操纵者量子上行链路 |
| MWG | Miniature Wormhole Generator | 微型虫洞发生器 |

### 4.7 农业、生物与资源

| 缩写 | 英文 | 中文 / 社区叫法 |
| --- | --- | --- |
| TGS | Tree Growth Simulator | 原木拟生场、大树场 |
| EIG | Extreme Industrial Greenhouse | 极限工业温室、大温室 |
| IF | Industrial Farm | 工业农场 |
| Mapiary | Mega Apiary | 巨型工业蜂箱 |
| BV | Bacterial Vat | 细菌培养槽 |
| BBB | Big Barrel Brewery | 大型啤酒酿造室 |
| CPI | Charcoal Pile Igniter | 木炭堆 |
| VM | Void Miner | 虚空采矿机 |
| EQ | Ender Quarry | 末影采石场 |
| ODP | Ore Drilling Plant | 采矿场 |
| FDR | Fluid Drilling Rig | 流体钻机、无尽流体钻机 |
| PGS | Planetary Gas Siphon | 行星气体钻机 |
| DEFC | Draconic Evolution Fusion Crafter | 龙研聚合装置 |
| HILE | Hyper-Intensity Laser Engraver | 高强度激光蚀刻机 |
| HIP | Hot Isostatic Pressurization Unit | 热等静压装置 |
| DEHP | Deep Earth Heating Pump | 深地热泵 |
| NA | Neutron Activator | 中子活化器 |
| PSS | Power Station | 能源站 |
| NAC | Nanochip Assembly Complex | 纳米芯片组装复合体 |
| PCB | PCB Factory | PCB 工厂 |

### 4.8 束流与特殊结构

| 缩写 | 英文 | 中文 / 社区叫法 |
| --- | --- | --- |
| BC | Beam Crafter | 束流合成器 |
| BM | Beam Mirror | 束流反射镜 |
| BS | Beam Splitter / Beam Stabilizer | 束流分流器 / 束流稳定器 |
| BEC | Bose-Einstein Condensate Line | 玻色-爱因斯坦凝聚态物质产线 |
| LATEX | L.A.T.E.X. | L.A.T.E.X. |
| LPF | Example Multiblock | 示例多方块，占位条目，不是正式机器 |

## 5. 仓、总线与接口

| 术语 | 英文 | 说明 |
| --- | --- | --- |
| 能源仓 | Energy Hatch | 给多方块供电 |
| 动力仓 | Dynamo Hatch | 输出电力 |
| 输入总线 | Input Bus | 输入物品 |
| 输出总线 | Output Bus | 输出物品 |
| 输入仓 | Input Hatch | 输入流体 |
| 输出仓 | Output Hatch | 输出流体 |
| 消声仓 | Muffler Hatch | 消声 / 污染相关 |
| 维护仓 | Maintenance Hatch | 维护相关 |
| 激光能源仓 | Laser Energy Hatch | 高功率激光输入 |
| 多安培能源仓 | Multi-Amp Energy Hatch | 多安培输入 |
| 数据访问仓 | Data Access Hatch | TecTech 研究相关 |
| 光学数据仓 | Optical Data Hatch | TecTech 研究相关 |

## 6. 材料形态与常见物品简称

| 术语 | 英文 | 说明 |
| --- | --- | --- |
| 锭 | Ingot | 金属锭 |
| 板 | Plate | 金属板 |
| 粉 | Dust | 粉末 |
| 粒 | Nugget | 小粒 |
| 块 | Block | 金属块 |
| 杆 | Rod | 金属杆 |
| 环 | Ring | 金属环 |
| 螺丝 | Screw | 螺丝 |
| 螺栓 | Bolt | 螺栓 |
| 齿轮 | Gear | 齿轮 |
| 小齿轮 | Small Gear | 小齿轮 |
| 转子 | Rotor | 涡轮转子 |
| 外壳 | Casing | 机器外壳 |
| 框架 | Frame | 结构框架 |
| 箔 | Foil | 金属箔 |
| 细线 | Fine Wire | 细导线 |
| 线缆 | Cable | 输电线缆 |
| 管道 | Pipe | 流体 / 物品管道 |
| 单元 | Cell | 流体单元 |
| 桶 | Bucket | 桶 |
| 罐 | Tank | 储罐 |
| 矿辞 | Ore Dictionary | 矿物词典 |
| 矿辞统一 | Ore Dictionary Unification | 统一不同模组的同名材料 |

## 7. 玩法、进度与社区黑话

| 说法 | 含义 |
| --- | --- |
| 搓 | 合成、制作，如“搓电路”“搓机器” |
| 手搓 | 不用自动化，手动合成 |
| 挂机 | 让机器或产线持续运行 |
| 刷 | Farm，重复获取 |
| 挖 | 采矿 |
| 拆 | 拆除机器或结构 |
| 搬 | 搬运产线或基地 |
| 搭 | 搭建结构 |
| 摆 | 摆放机器、布局 |
| 走线 / 拉线 | 布置电缆、管道或物流 |
| 开荒 | 新档起步阶段 |
| 前期 / 中期 / 后期 / 终局 | 进度阶段 |
| 毕业 | 完成整合包主要目标 |
| 通关 | 打完主线 |
| 星门 | GTNH 终局目标之一 |
| 开门 | 完成星门相关目标 |
| 飞升 | 进入终局 / 完成终极目标 |
| 抄作业 | 照搬他人的产线或布局 |
| 作业 | 可参考的产线方案、攻略 |
| 轮椅 | 社区口语，指非常省心、容错高的方案 |
| 坐牢 | 长时间重复劳动、卡在枯燥阶段 |
| 上班 | 每天固定做一轮维护和产出 |
| 打工 / 搬砖 | 重复刷资源 |
| 下矿 | 去挖矿 |
| 探矿 / 找矿 | 找矿脉 |
| 矿脉 | Ore Vein |
| 卡进度 | 被某个材料、机器或电压卡住 |
| 跳科技 | 跳过阶段做后面的内容 |
| 逃课 | 用取巧方式绕过正常进度 |
| 邪道 | 非主流但有效的取巧打法 |
| 版本答案 | 当前版本最强或最省心的方案 |
| T0 / T1 | 强度分级 |
| 毕业装 | 终局装备 |
| 过渡装 | 临时过渡装备 |
| 开图 | 开始探索或开新地图 |
| 跑图 | 长距离移动、探索 |
| 刷图 | 反复刷某个区域 |
| 拆家 | 拆掉自己或别人的基地 |
| 读档 | 回档 |
| 重开 | 重新开档 |
| 联机 / 单人 / 多人 | 游戏模式 |
| 存档 / 种子 | Save / Seed |
| 整合包 / 配置 | Modpack / Config |
| 崩溃 / 报错 / 日志 | Crash / Error / Log |

## 8. 故障与问题黑话

| 说法 | 含义 |
| --- | --- |
| 卡配方 | 机器不执行预期配方 |
| 卡电 | 供电不足或电网问题 |
| 断电 | 电力中断 |
| 跳闸 | 电网或保护机制断开 |
| 烧线 | 线缆过载损坏 |
| 爆仓 | 存储或输出满仓 |
| 堵管 / 堵线 | 管道或物流堵塞 |
| 回流 | 流体或物品回流 |
| 串味 | 不同流体混在一起 |
| 堆温 | 温度持续累积 |
| 过热 | 机器或反应堆温度过高 |
| 降频 | 因供电或温度导致速度下降 |
| 掉帧 / 卡顿 | 客户端性能问题 |
| 崩档 / 坏档 | 存档损坏 |
| 炸机 / 爆机 | 机器爆炸或严重损坏 |
| 烧机器 | 机器因过压、过热等损坏 |
| 掉压 | 电压不足 |
| 缺料 / 断料 | 输入不足 |
| 溢仓 | 输出溢出 |

## 9. 易混缩写

| 缩写 | 可能含义 | 备注 |
| --- | --- | --- |
| BM | 束流反射镜 / Blood Magic | 看语境，机器表单里通常是前者 |
| BC | 束流合成器 / BuildCraft | 看语境 |
| CPU | 澄清净化单元 / AE2 合成 CPU | 净化单元语境下是前者 |
| IC | 工业离心机 / IndustrialCraft 2 | 机器表单里通常是前者 |
| SG | 星门 / 大型蒸汽研磨机 | 终局语境是星门 |
| RS | 研究站 / Refined Storage | 看语境 |
| MFE | 磁通量效应监视器 / IC2 MFE 储电盒 | 看语境 |
| EF | 异星铸造塔 / 其他 | 以具体机器表为准 |
| BS | 束流分流器 / 束流稳定器 | 两者都可能 |
| AL | 装配线 | 也可能指其他 Assembly Line |
| PA | 处理阵列 | 也可能指其他 Processing Array |
| SE | 宇宙电梯 | 也可能指其他缩写 |
| DC | 无人机控制中心 / 直流电 | 看语境 |
| NA | 中子活化器 / 钠 | 材料语境是钠 |
| TB | 地热锅炉 / 太字节 | 看语境 |
| CF | 凛冰冷冻机 / 其他 | 看语境 |
| EQ | 末影采石场 / 装备 | 看语境 |
| VM | 虚空采矿机 / 虚拟机 | 看语境 |
| HIP | 热等静压装置 / 其他 | 看语境 |
| GC | Galacticraft / 其他 | 看语境 |
| GT | GregTech / 其他 | 本项目语境是格雷 |
| NH | New Horizons | 一般无歧义 |
| TT | TecTech | 一般无歧义 |
| BW | Bartworks | 一般无歧义 |
| PP | GTPlusPlus | 也写作 GT++ |
| AE | Applied Energistics | AE2 是第二代 |
| ME | Matter Energy | AE2 网络前缀 |
| EU | Energy Unit | 格雷能量单位 |
| RF | Redstone Flux | 其他模组能量单位 |
| FE | Forge Energy | 其他模组能量单位 |

## 10. 单位与符号

| 符号 | 含义 |
| --- | --- |
| EU | 格雷能量单位 |
| EU/t | 每 tick 能量，常用来表示功率 |
| V | 电压 |
| A | 安培 |
| mB | 毫桶，1,000 mB = 1 桶 |
| L | 升 |
| kL | 千升 |
| B | 桶 |
| t | tick，约 1/20 秒 |
| s | 秒 |
| min | 分钟 |
| h | 小时 |
| TPS | 每秒 tick 数 |
| FPS | 每秒帧数 |
| RAM | 内存 |
| GB / MB | 容量单位 |

---

## 11. 中文简称与口语压缩

中文社区习惯把长机器名压成两三个字，常见规律是：

- **大 X**：单方块机器的多方块版本，如大化反、大离心、大搅拌。
- **巨 X**：Mega 系列，如巨化反、巨蒸馏、巨高炉。
- **特大 X**：XL 系列，如特大燃气、特大蒸汽。
- **X 厂 / X 站 / X 机**：按功能压缩，如洗矿厂、电站、钻机。

同一简称可能对应单方块和多方块两台机器，看到“大/巨/特大”时再确认等级。

### 11.1 机器与结构

| 中文简称 | 全称 | 备注 |
| --- | --- | --- |
| 高炉 / 大高炉 | 工业高炉 EBF | 原版高炉、砖高炉也会简称高炉 |
| 砖高 | 砖高炉 BBF | |
| 合金炉 | 合金冶炼炉 ABS | |
| 巨合金 | 巨型合金冶炼炉 MABS | |
| 化反 / 大化反 | 大型化学反应釜 LCR | 单方块是化学反应釜 |
| 巨化反 | 巨型化学反应釜 MCR | |
| 蒸馏 / 大蒸馏 | 蒸馏塔 DT | |
| 巨蒸馏 | 巨型蒸馏塔 MDT | |
| 真空 / 大真空 | 真空冷冻机 VF | |
| 大冰箱 / 冰箱 | 真空冷冻机 VF | 吸热冰箱是 EnF，别混 |
| 巨真空 | 巨型真空冷冻机 MVF | |
| 裂化 / 大裂化 | 石油裂化机 OCU | |
| 巨裂化 | 巨型石油裂化机 MOC | |
| 热交 / 大热交 | 大型热交换机 LHE | |
| 超热交 | 超级热交换机 EHE | |
| 特大热交 | 特大热交换机 WWXL | |
| 燃气 / 大燃气 | 大型燃气涡轮 LGT | |
| 特大燃气 | 特大燃气涡轮 XLGT | |
| 蒸汽 / 大蒸汽 | 大型蒸汽涡轮 LST | |
| 高压蒸汽 | 大型高压蒸汽涡轮 LST-HP | |
| 超临界 | 超临界蒸汽涡轮 LST-SC | |
| 特大蒸汽 | 特大蒸汽涡轮 XLST | |
| 特大高压蒸汽 | 特大高压蒸汽涡轮 XLHPT | |
| 特大超临界 | 特大超临界蒸汽涡轮 XLSCT | |
| 等离子 / 大等离子 | 大型等离子涡轮 LPT | |
| 特大等离子 | 特大等离子涡轮 XLPT | |
| 内燃 / 大内燃 | 大型内燃引擎 LCE | |
| 极限内燃 | 极限内燃引擎 ECE | |
| 电容 / 大电容 / 兰波顿 | 兰波顿超级电容库 LSC | |
| 阵列 | 处理阵列 PA | |
| 装配 / 大装配 | 装配线 AL | |
| 部装 | 部件装配线 CoAL | |
| 电路装配 | 电路装配线 CAL | |
| 进阶装配 | 进阶装配线 AAL | |
| 大自动装配 | 大规模自动装配机 LSAA | |
| 分子装配 / 分子机 | 大型分子装配室 LMA | |
| 量子机 | 量子计算机 QC | |
| 研究站 / 研究 | Research Station RS | |
| 电梯 / 大电梯 | 宇宙电梯 SE | |
| 星门 / 门 | Stargate SG | 也指大型蒸汽研磨机 |
| 眼 / 大眼 | 鸿蒙之眼 EOH | |
| 锻炉 | 诸神之锻炉 Gorge | |
| 等离子锻炉 | 超维度等离子锻炉 DTPF | |
| 量子操纵 | 量子操纵者 QFT | |
| 等离子搅拌 | 超维度等离子搅拌机 TPM | |
| 离心 / 大离心 | 工业离心机 IC | |
| 搅拌 / 大搅拌 | 工业搅拌机 IMM | |
| 压模 / 大压模 | 工业压模机 IEM | |
| 卷板 / 大卷板 | 工业卷板机 IFP | |
| 洗矿 / 大洗矿 | 工业洗矿厂 OWP | |
| 粉碎 / 大粉碎 | 工业粉碎机 IMS | |
| 切割 / 大切割 | 工业切割机 ICF | |
| 线缆 / 大线缆 | 工业线缆机 IWF | |
| 电弧 / 大电弧 | 工业电弧炉 IAF | |
| 锻造 / 大锻造 | 工业锻造锤 ISH | |
| 浮选 | 工业浮选机 FCR | |
| 矿处 | 集成矿石处理厂 IOF | |
| 温室 / 大温室 | 极限工业温室 EIG | |
| 树场 / 大树场 | 原木拟生场 TGS | |
| 蜂箱 / 大蜂箱 | 巨型工业蜂箱 Mapiary | |
| 细菌 | 细菌培养槽 BV | |
| 虚空矿 / 虚空矿机 | 虚空采矿机 VM | |
| 末影采石 | 末影采石场 EQ | |
| 矿场 | 采矿场 ODP | |
| 钻机 / 大钻机 | 流体钻机 FDR | |
| 气体钻机 / 气钻 | 行星气体钻机 PGS | |
| 龙研聚合 | 龙研聚合装置 DEFC | |
| 热等静压 | 热等静压装置 HIP | |
| 地热泵 | 深地热泵 DEHP | |
| 活化器 | 中子活化器 NA | |
| 电站 | 能源站 PSS | |
| 水厂 | 净水厂 WPP | |
| 半流燃 | 大型半流体燃烧器 LSB | |
| 中和 | 大型中和引擎 LNE | |
| 化学引擎 | 通用化学燃料引擎 UCFE | |
| 硅岩精炼 | 硅岩燃料精炼厂 NFR | |
| 大硅岩 | 大型硅岩反应堆 LNR | |
| 湮灭矩阵 / 湮灭 | 屏蔽拉格朗日湮灭矩阵 SLAM | |
| 反物质序列 | 半稳定反物质稳定序列器 SSASS | |
| 玻色线 | 玻色-爱因斯坦凝聚态产线 BEC | |
| 束流合成 | 束流合成器 BC | |
| 束流镜 | 束流反射镜 BM | |
| 分流器 / 稳定器 | 束流分流器 / 束流稳定器 BS | |
| 变压器 | 有源变压器 AT | |
| 仓库 | 亚马逊仓库 AWD | |
| 啤酒厂 | 大型啤酒酿造室 BBB | |
| 炭堆 | 木炭堆 CPI | |
| 电路板厂 | PCB 工厂 PCB | |
| 纳米芯片 | 纳米芯片组装复合体 NAC | |

### 11.2 材料与物品

| 中文简称 | 全称 | 备注 |
| --- | --- | --- |
| 不锈 | 不锈钢 | |
| 高钢 | 高速钢 HSS | |
| 钨钢 | 钨钢 | |
| 铱锇 | 铱锇合金 | |
| 硅岩 | Naquadah | |
| 硅岩合金 | Naquadah Alloy | |
| 三钛 | Trinium | |
| 龙 / 龙锭 | Draconium | |
| 觉醒龙 | Awakened Draconium | |
| 中子 / 中子素 | Neutronium | |
| 反物质 | Antimatter | |
| 简并 | 简并态物质 | |
| 奇点 | Singularity | |
| 时空 | Space-Time | |
| 虚空 | Void Metal | |
| 神秘 | Thaumium | |
| 源质 | Essentia | |
| 魔力 | Mana | |
| 灵气 | Vis | |
| LP | 生命点 | 血魔法 |
| UU | UU 物质 | |
| 废料 | Scrap | |
| PE | 聚乙烯 | |
| PVC | 聚氯乙烯 | |
| PTFE | 聚四氟乙烯 | |
| PBI | 聚苯并咪唑 | |
| PPS | 聚苯硫醚 | |
| PI | 聚酰亚胺 | |
| 环氧 | 环氧树脂 | |
| ABS | 丙烯腈-丁二烯-苯乙烯 | 与合金冶炼炉缩写冲突 |
| SBR | 丁苯橡胶 | |
| NBR | 丁腈橡胶 | |
| 硅胶 | 硅橡胶 | |
| 氟胶 | 氟橡胶 | |
| 玻纤 | 玻璃纤维 | |
| 碳纤 | 碳纤维 | |
| 碳管 | 碳纳米管 | |
| 石墨烯 | Graphene | |
| 富勒烯 | Fullerene | |
| 镧系 | Lanthanides | |
| 稀土 | Rare Earth | |
| 铂系 | Platinum Group | |
| 贵金属 | Precious Metals | |
| 板子 | 电路板 / 金属板 | 看语境 |
| 芯片 | 集成电路 / 芯片 | |
| 处理器 | Processor | |
| 主板 | Mainframe | |
| 真空管 | Vacuum Tube | |
| 二极管 / 晶体管 | Diode / Transistor | |
| 电阻 / 电容 / 电感 | Resistor / Capacitor / Inductor | |
| 线圈 | Coil | |
| 磁铁 | Magnet | |
| 超导 | Superconductor | |
| 晶圆 | Wafer | |
| 镜头 | Lens | |
| 棱镜 | Prism | |
| 传感器 | Sensor | |
| 发射器 | Emitter | |
| 机械臂 | Robot Arm | |
| 传送带 | Conveyor | |
| 泵 | Pump | |
| 马达 | Motor | |
| 活塞 | Piston | |
| 电池 | Battery | |

### 11.3 工艺与动作

`电解`、`离心`、`洗矿`、`粉碎`、`研磨`、`浮选`、`焙烧`、`煅烧`、`浸出`、`萃取`、`蒸馏`、`裂化`、`重整`、`聚合`、`缩聚`、`加氢`、`脱硫`、`氧化`、`还原`、`氯化`、`氟化`、`硝化`、`磺化`、`酯化`、`水解`、`中和`、`结晶`、`干燥`、`烧结`、`退火`、`淬火`、`回火`、`渗碳`、`氮化`、`电镀`、`蚀刻`、`光刻`、`掺杂`、`切片`、`抛光`、`焊接`、`轧制`、`挤压`、`拉丝`、`锻造`、`铸造`。

这些绝大多数就是配方名本身，中文社区一般不再进一步压缩；口语里常见的动作是
“搓、刷、挖、拆、搬、搭、摆、走线、拉线、挂机”。

### 11.4 模组中文简称

| 简称 | 全称 |
| --- | --- |
| AE | 应用能源 |
| IC | 工业时代 |
| TC | 神秘时代 |
| BM | 血魔法 |
| Botania | 植物魔法 |
| Forestry | 林业 |
| RC | 铁路 |
| BC | 建筑 |
| TiC | 匠魂 |
| EIO | 末影接口 |
| GC | 星系 |
| GS | 星系空间 |
| DE | 龙之研究 |
| 无尽 | 无尽贪婪 |
| ExU | 额外实用 |
| OpenBlocks | 开放方块 |
| Forbidden Magic | 禁忌魔法 |
| Thaumic Tinkerer | 神秘工匠 |
| Witchery | 巫术 |
| AM2 | 魔法艺术 |
| GT++ | 格雷扩展 |
| TT | TecTech |
| BW | Bartworks |

### 11.5 AE2 与物流

| 简称 | 全称 |
| --- | --- |
| ME 网 | ME 网络 |
| 控制器 | ME 控制器 |
| 驱动器 | ME 驱动器 |
| 元件 | 存储元件 |
| 合成存储 | 合成存储 |
| CPU | 合成 CPU |
| 并行单元 | 并行处理单元 |
| 供应器 | 样板供应器 |
| 接口 | ME 接口 |
| 存储总线 | 存储总线 |
| 输入总线 | 输入总线 |
| 输出总线 | 输出总线 |
| 终端 | ME 终端 |
| 无线终端 | 无线终端 |
| 量子桥 | 量子网络桥 |
| 空间塔 | 空间塔 |
| P2P | P2P 隧道 |
| 频道 | 频道 |
| 子网 | 子网 |
| 优先级 | 优先级 |
| 分子机 | 分子装配室 |
| 样板 | 样板 |
| 处理样板 | 处理样板 |
| 合成样板 | 合成样板 |

### 11.6 阶段与进度

`石器`、`蒸汽`、`电力`、`太空`、`星门`、`前期`、`中期`、`后期`、`终局`、`毕业`、`通关`、`开荒`、`卡进度`、`跳科技`、`逃课`、`邪道`、`版本答案`、`T0/T1`、`毕业装`、`过渡装`。

### 11.7 易混中文简称

| 简称 | 可能指 | 说明 |
| --- | --- | --- |
| 高炉 | 原版高炉 / 砖高炉 / 工业高炉 | 看语境 |
| 冰箱 | 真空冷冻机 / 吸热冰箱 | 大冰箱通常是 VF |
| 化反 | 化学反应釜 / 大型化学反应釜 | 大化反是 LCR |
| 装配 | 装配线 / 部件装配线 / 电路装配线 | 看前缀 |
| 蒸馏 | 蒸馏塔 / 蒸馏室 | 通常指 DT |
| 离心 | 离心机 / 工业离心机 | 看单方块/多方块 |
| 搅拌 | 搅拌机 / 工业搅拌机 | 看语境 |
| 压模 | 压模机 / 工业压模机 | 看语境 |
| 卷板 | 卷板机 / 工业卷板机 | 看语境 |
| 洗矿 | 洗矿机 / 工业洗矿厂 | 看语境 |
| 粉碎 | 粉碎机 / 工业粉碎机 | 看语境 |
| 切割 | 切割机 / 工业切割机 | 看语境 |
| 线缆 | 线缆机 / 线缆 | 看语境 |
| 电弧 | 电弧炉 / 工业电弧炉 | 看语境 |
| 锻造 | 锻造锤 / 工业锻造锤 | 看语境 |
| 矿场 | 采矿场 / 矿脉 | 看语境 |
| 钻机 | 流体钻机 / 采矿钻机 | 看语境 |
| 电站 | 能源站 / 发电站 | 看语境 |
| 水厂 | 净水厂 / 水泵 | 看语境 |
| 电梯 | 宇宙电梯 / 普通电梯 | 看语境 |
| 星门 | 星门 / 门 | 看语境 |
| 眼 | 鸿蒙之眼 / 末影之眼 | 看语境 |
| 锻炉 | 诸神之锻炉 / 超维度等离子锻炉 | 看语境 |
| 量子 | 量子计算机 / 量子操纵者 / 量子处理器 | 看语境 |
| 研究 | 研究站 / 研究 | 看语境 |
| 电容 | 电容 / 兰波顿超级电容库 | 看语境 |
| 阵列 | 处理阵列 / 存储阵列 | 看语境 |
| 仓库 | 亚马逊仓库 / 普通仓库 | 看语境 |
| 啤酒 | 大型啤酒酿造室 / 啤酒 | 看语境 |
| 炭堆 | 木炭堆 / 木炭 | 看语境 |
| 电路板 | PCB 工厂 / 电路板 | 看语境 |
| 纳米 | 纳米芯片 / 纳米处理器 / 纳米盔甲 | 看语境 |
| 板子 | 电路板 / 金属板 | 看语境 |

---

## 12. 装配线 / 组装家族（“X 装”）

这是中文社区最容易混的一组。`装` 既可以指装配线，也可以指组装机，必须看后缀。

| 简称 | 全称 | 缩写 | 阶段 | 备注 |
| --- | --- | --- | --- | --- |
| 普装 | 装配线 | AL | IV | 最普通的装配线 |
| 进装 | 进阶装配线 | AAL | LuV | `进装` 不是“进阶装备” |
| 部装 | 部件装配线 | CoAL | UV | 部件专用 |
| 电装 | 电路装配线 | CAL | LuV | 也常指单方块电路组装机，歧义 |
| 巨电装 | 纳米芯片组装复合体 | NAC | UEV | 不是 CAL 的巨型版 |
| 白组装 | 大规模自动装配机 v1.01 | LSAA | ZPM | “白”是社区梗 |
| 大分子 | 大型分子装配室 | LMA | IV | 也指大型分子重组仪 |
| 精密 / 精密组装机 | 精密自动组装机 MT-3662 | — | — | 单方块组装机 |
| 九合一 | 大型加工厂 | — | — | 多功能加工厂 |
| 大哥 | 处理阵列 | PA | — | 梗名 |
| 太空组装 | 太空组装模块 | — | UHV | 太空电梯模块 |

记忆点：

- **普装 → 进装 → 部装** 是三条不同产线，不是同一条线的升级。
- **电装** 既是电路装配线（CAL），也可能是电路组装机（单方块）。
- **巨电装** 是纳米芯片组装复合体（NAC），不是“巨型电路装配线”。
- **白组装** 是 LSAA，名字来自社区梗，不是官方颜色。

## 13. 净化单元“X 级水”

社区按等级把净化单元叫“几级水”，这是非常典型的一组黑话：

| 简称 | 全称 | 缩写 |
| --- | --- | --- |
| 一级水 | 澄清净化单元 | CPU |
| 二级水 | 臭氧净化单元 | OPU |
| 三级水 | 絮凝净化单元 | FPU |
| 四级水 | PH 中和净化单元 | NPU / PNPU |
| 五级水 | 极端温度波动净化单元 | ETPU / TPU |
| 六级水 | 高能激光净化单元 | HELPU / LPU |
| 七级水 | 残留净化剂除气机净化单元 | DPU / RDDPU |
| 八级水 | 绝对重子完美净化单元 | BPU |

注意：

- “水”不是水资源，而是净化单元系列的社区代称。
- `CPU` 在这里是澄清净化单元，不是电脑 CPU，也不是 AE2 合成 CPU。
- 八级水也写作“级八水”。

## 14. 高频梗名与危险别名

Wiki 和群聊里还有一批梗名、谐音名和容易冒犯的别名。它们确实有人用，但不适合
在正式回答里直接复述。

| 别名 | 目标 | 类型 |
| --- | --- | --- |
| 厕所 | 超净间 | 梗名 |
| homo / homo之眼 | 鸿蒙之眼 | 梗名 |
| 包皮机 / 包线机 | L.A.T.E.X. | 粗俗梗名，正式场合避免 |
| 大哥 | 处理阵列 PA | 梗名 |
| 巨炖 / 巨炖屎 | 巨型合金冶炼炉 MABS | 梗名 |
| 双马尾 / 大蟑螂 | 热等静压装置 HIP | 梗名 |
| 紫色甜甜圈 / 抽奖机 / 回旋 | COMET-紧凑式回旋加速器 | 梗名 |
| 黑色甜甜圈 | 硅岩燃料精炼厂 NFR | 梗名 |
| 盐塔 | 太阳能塔 | 梗名 |
| 大凿子 | 工业 3D 复印机 | 梗名 |
| 大棚 | 工业农场 IF | 口语 |
| 龙堆 | 神龙反应堆 | 口语 |
| 神锻 | 诸神之锻炉 Gorge | 口语 |
| 量操 | 量子操纵者 QFT | 口语 |
| 虚采 | 虚空采矿场 VM | 口语 |
| 大 UU / UU 机 | 物质发生器 CPU | 口语 |
| 小 UU | 质量发生器 | 口语 |
| 电高炉 / 工高 | 工业高炉 EBF | 口语 |
| 土高 | 砖高炉 BBF | 口语 |
| 巨冰 | 巨型真空冷冻机 MVF | 口语 |
| 巨高 | 巨型工业高炉 MEBF | 口语 |
| 巨蒸 | 巨型蒸馏塔 MDT | 口语 |
| 巨蜂 / 巨蜂箱 | 巨型工业蜂箱 Mapiary | 口语 |
| 巨化 / 巨化反 | 巨型化学反应釜 MCR | 口语 |
| 巨裂化 | 巨型石油裂化机 MOC | 口语 |
| 巨固化 | 异星铸造塔 EF | 口语 |
| 大界 | 特大超临界蒸汽涡轮 XLSCT | 口语 |
| 大高压 | 特大高压蒸汽涡轮 XLHPT | 口语 |
| 蓝内燃 | 极限内燃引擎 ECE | 口语 |
| 蓝搅拌 | 超维度等离子搅拌机 TPM | 口语 |
| 大热离 / 热离 | 工业热力精炼厂 LTR | 口语 |
| 大酸性 | 大型中和引擎 LNE | 口语 |
| 通化 | 通用化学燃料引擎 UCFE | 口语 |
| 有源 | 有源变压器 AT | 口语 |
| 流提 / 大流提 | 流体提取机 / 大型流体提取机 LFE | 口语 |
| 固化 / 大固化 | 流体固化器 / 流体塑形机 | 口语 |
| 大装罐 | 涡轮装罐机 Pro | 口语 |
| 大打包 | 亚马逊仓库 AWD | 口语 |
| 大酿造 | 大型啤酒酿造室 BBB | 口语 |
| 大提取 | 剖析提取装置 | 口语 |
| 大复制 | 大型元素复制机 | 口语 |
| 大衰变 | 放射物衰变库 | 口语 |
| 大干燥 | 真空干燥炉 | 口语 |
| 大加热 | 工业流体加热器 | 口语 |
| 大碎石 | 工业碎石机 | 口语 |
| 大筛选 | 工业筛选机 | 口语 |
| 大车床 | 工业精密车床 IPL | 口语 |
| 大高压釜 | 工业高压釜 | 口语 |
| 大电解 | 工业电解机 | 口语 |
| 大冲压 / 大卷板 | 工业辊压机 | 口语，注意与卷板机冲突 |
| 线轧 / 线材轧机 | 工业线缆机 IWF | 口语 |
| 锻锤 | 工业锻造锤 ISH | 口语 |
| 大激光 | 高强度激光蚀刻机 HILE | 口语 |
| 激光 | 精密激光蚀刻机 | 口语 |
| 电聚爆 | 电动聚爆压缩机 EIC | 口语 |
| 进阶聚爆 | 进阶聚爆压缩机 | 口语 |
| 电析 | 电磁离析机 | 口语 |
| 磁化 | 两极磁化机 | 口语 |
| 大磁化 | 磁通量效应监视器 MFE | 口语 |
| 特斯拉 | 特斯拉电塔 | 口语 |
| RTG | 放射性同位素温差发电机 | 缩写 |
| 空冻塔 | 水冷塔 | 口语 |
| 渔场 | 珠海渔场 | 口语 |
| 渴饮 | 渴饮储罐 | 口语 |
| YOT | YOT 储罐 | 缩写 |
| 丹哥 | 丹格特蒸馏厂 | 梗名 |
| 黑洞 | 亚稳态黑洞遏制场 | 口语 |
| 戴 | 戴森云地面单元 | 口语 |
| 无人机 | 无人机控制中心 | 口语 |
| 靶仓 | 束流靶室 | 口语 |
| 束流分配器 | 束流分流器 BS | 口语 |
| 源神 | 大型源质发电机 | 梗名 |
| 大炼金 / 大冶炼 | 大型源质冶炼厂 LES | 口语 |
| 九合一 | 大型加工厂 | 口语 |
| 大分子 | 大型分子装配室 / 大型分子重组仪 | 歧义 |
| 电装 | 电路装配线 / 电路组装机 | 歧义 |
| 大卷板 | 工业辊压机 / 卷板机 | 歧义 |
| 大钻机 | 流体钻机 FDR | 口语 |
| 大采矿 | 采矿场 ODP | 口语 |
| 小采矿 | 采矿机 | 口语 |
| 超临界 | 特大超临界蒸汽涡轮 XLSCT | 口语 |
| 小超临界 | 超临界蒸汽涡轮 LST-SC | 口语 |
| 大压缩 | 大型电动压缩机 LEC | 口语 |
| 蒸汽大压缩 | 大型蒸汽压缩机 | 口语 |
| 蒸汽大合金 | 大型蒸汽合金炉 | 口语 |
| 蒸汽大搅拌 | 大型蒸汽搅拌机 | 口语 |
| 蒸汽大洗矿 | 大型蒸汽洗矿厂 | 口语 |
| 蒸汽大粉碎 | 大型蒸汽研磨机 | 口语 |
| 蒸汽大离心 | 大型蒸汽离心机 | 口语 |
| 蒸汽大锻造 | 大型蒸汽锻造锤 | 口语 |

> 数据质量提醒：Wiki 别名里存在少量错误或串台，例如“放热壁炉”的别名中出现了
> “巨型工业高炉 / 巨高”。做检索时应把别名标成候选，并对冲突项保留 `ambiguous`
> 标记，不要直接把别名当唯一事实。

---

## 附：仓库内可用的别名数据

- `knowledge/gtnh_common_aliases.jsonl`：人工整理的常见俗称，目前条目较少。
- `knowledge/gtnh_wiki_aliases.jsonl`：从 Wiki 抽取的别名，其中 `alias_type=abbreviation` 约 272 条。
- `knowledge/gtnh_wiki_multiblocks.jsonl`：多方块机器及其结构信息。

如果需要让机器人稳定回答“这个缩写是什么机器”，建议把本表整理成
`alias -> target_title` 的结构化 JSONL，并对歧义缩写加 `ambiguous` 标记，
而不是只靠模型记忆。
