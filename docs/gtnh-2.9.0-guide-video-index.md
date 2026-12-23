# GTNH 2.9.0 攻略与视频索引

检索日期：2026-12-02

目标：为“结合基地实际情况给建议”建立可追溯的文字攻略、视频和社区经验索引。
只收录正常 GTNH 2.9.x 内容，不采用 Extra Nerf、Hardgate、额外极限挑战或改版整合包。

## 版本边界

- 2.9.0 是稳定版，发布于 2026-10-31。
- 当前官方最新稳定版是 2.9.2，但本项目当前目标版本是 2.9.0。
- 2.9 系列视频可能录制于 Beta、RC 或 2.9.1/2.9.2；只有标题、简介或变更记录明确对应 2.9.0 时，才能直接当作 2.9.0 精确事实。
- 通用机制视频可用于理解方法和产线结构，但其中的精确配比、功率和结构必须回到 2.9.0 数据或源码核实。

官方版本历史：

- https://www.gtnewhorizons.com/version-history/

2.9.0 官方完整变更日志：

- https://github.com/GTNewHorizons/DreamAssemblerXXL/blob/master/releases/changelogs/changelog%20from%202.8.4%20to%202.9.0.md

## 排除规则

以下来源不进入基地建议证据集：

- 标题或正文包含 `Extra Nerf`、`Extranerf`、`Hardgate`、`硬核模式` 的 GTNH 视频。
- 修改正常配方、发电、任务门槛或机器数值的挑战整合包。
- 只展示毕业存档、但不说明机器结构、输入输出和版本的自媒体内容。
- 无发布日期、无版本说明且与当前配方明显冲突的旧攻略。

搜索中曾出现 Extra Nerf 系列和 Hardgate 实况，本索引已排除这些链接。

## 来源等级

| 等级 | 来源 | 用法 |
|---|---|---|
| A | GTNH 官方版本页、官方变更日志、官方中英文 Wiki | 版本事实、配方变化、迁移检查、机制定义 |
| B | 明确按 2.9.0 制作并展示版本的攻略或视频 | 开局路线、基地规划、阶段实战、产线展示 |
| C | GTNH 官方 Wiki 推荐的第三方机制视频 | 理解机器、AE2、矿物、铂线、装配线和终局机制 |
| D | Reddit、B 站普通玩家经验 | 发现常见卡点、基地布局思路和失败案例，不直接作为数值证据 |

冲突处理：

1. A 级来源优先。
2. 精确配方、机器结构、能耗和任务前置优先查当前数据库或 2.9.0 源码。
3. B 级视频可用于判断“这个阶段该先做什么”和“基地通常如何分区”。
4. C 级视频若未标明 2.9，只引用机制原理，不引用具体数值。
5. D 级内容只作为候选假设，必须再用 A/B 级来源确认。

## 更新与迁移指南

### GTNH 2.9.0 官方变更日志

- 链接：https://github.com/GTNewHorizons/DreamAssemblerXXL/blob/master/releases/changelogs/changelog%20from%202.8.4%20to%202.9.0.md
- 用途：确认正常 2.9.0 的机器重做、CropsNH、AE2、任务书、后期多方块和材料变化。
- 优先级：A。

### 社区整理版 2.9.0 变更日志

- 总入口：https://changelog.gtnh.ogricanx.ch/2.8.4_to_2.9.0/
- 升级前检查：https://changelog.gtnh.ogricanx.ch/2.8.4_to_2.9.0/before-you-update.html
- 用途：基地迁移、机器是否必须重建、物品失效、配方改动和兼容性。
- 优先级：A-/B，内容与官方变更日志对应，但仍以官方源码为准。

从 2.8.4 升级时，应先检查：

- 蒸汽、燃料、作物加工和矿物处理这些维持基地运行的产线。
- CropsNH 作物、种子、生长条件和旧 IC2 作物自动化。
- AE2 样板、流体接口、P2P、阻挡卡和库存维持。
- 机器主机模式、仓室位置、线圈、玻璃等级和多方块结构。
- 可能被删除或替换的仓室、线缆、方块和中间材料。

### Arcturus 2.9.0 更新攻略

- 链接：https://arcturus-official.eu/wiki/en/gtnh/2-9-0-update
- 用途：升级后先检查哪些产线、CropsNH、AE2 和大型多方块。
- 优先级：B。
- 要点：
  - 旧多方块主机不一定立刻需要拆除。
  - 矿洗与化学浸洗、弯曲与成型等旧控制器可能已拆分。
  - CropsNH 会改变农场、种子和自动断种逻辑。
  - AE2 更新后应实际测试物品合成、流体合成和接口库存。
  - 钛路线、Bioware SoC 焊料和 NAC 电路需要重新核对。

### HypeServ 2.9 更新页

- 发布说明：https://hypeserv.com/en/blog/gtnh-2-9-released
- 2.9 概览：https://hypeserv.com/en/blog/gtnh-2.9-what's-new-and-how-to-play-it-on-a-server
- 用途：确认稳定版发布时间、Java 版本、迁移前备份和大版本变化。
- 优先级：B。

## 官方 Wiki 文字攻略

英文 Wiki：

- 视频总表：https://wiki.gtnewhorizons.com/wiki/Video_Guides
- 新手建议：https://wiki.gtnewhorizons.com/wiki/Beginner_Tips
- 电力：https://wiki.gtnewhorizons.com/wiki/Power_Generation
- 石油：https://wiki.gtnewhorizons.com/wiki/Oil
- 聚乙烯：https://wiki.gtnewhorizons.com/wiki/Polyethylene_Processing
- 矿物处理概念：https://wiki.gtnewhorizons.com/wiki/Ore_Processing_Concepts
- 铂处理：https://wiki.gtnewhorizons.com/wiki/Platinum_Line
- AE2：https://wiki.gtnewhorizons.com/wiki/Applied_Energistics_2
- AE2 良好实践：https://wiki.gtnewhorizons.com/wiki/Good_Practices_With_AE
- CropsNH：https://wiki.gtnewhorizons.com/wiki/CropsNH
- 装配线：https://wiki.gtnewhorizons.com/wiki/Assembly_Line
- 安装与迁移：https://wiki.gtnewhorizons.com/wiki/Installing_and_Migrating

中文 Wiki：

- 任务书：https://gtnh.huijiwiki.com/wiki/任务
- 2.9.0 工艺流程索引：https://gtnh.huijiwiki.com/wiki/工艺流程
- 当前数据库：https://gtnh.huijiwiki.com/wiki/Project:Database
- 2.9.0 版本页：https://gtnh.huijiwiki.com/wiki/版本/2.9.0

官方 Wiki 说明其视频推荐不是 GTNH 官方背书，但受到社区认可；部分视频可能随版本更新而过时。

## 英文视频

### 版本变化与质量改进

- GTNH 2.9 - New Features and Changes Overview
  - https://www.youtube.com/watch?v=TdC6xOhhZ4E
  - 用途：2.9 机器、多方块、AE2、CropsNH、后期内容和平衡变化。
  - 版本：2.9 专用。
- Top 10 Quality of Life Features for GTNH 2.9
  - https://www.youtube.com/watch?v=Q6n6HzVQQ0Q
  - 用途：2.9 的体验改善，适合检查基地操作是否存在不必要的手工步骤。
  - 版本：2.9 专用。
- New Feature Overview - GTNH 2.9 - ME Storage Reshuffle
  - https://www.youtube.com/watch?v=8X6II3bc3tM
  - 用途：2.9 AE2 存储和样板变化。
  - 版本：2.9 专用。

### 基地规划与完整实况

- How to Plan Your Base in Early GTNH 2.9
  - https://www.youtube.com/watch?v=QPex4_GTffs
  - 用途：蒸汽、LV、作物处理、焦炉、树场和后续扩建空间。
  - 版本：2.9 专用。
- Our first GTNH 2.9.0 World! | Cozy Acres tour & world download
  - https://www.youtube.com/watch?v=PTqAum0Z4w4
  - 用途：2.9.0 基地分区、蒸汽、LV-HV 布局、石油莓、钢和铝。
  - 版本：2.9.0 专用。
- GTNH 2.9 Stargate Base & Review
  - https://www.youtube.com/watch?v=ZnXHFYrrxf0
  - 用途：终局基地、物流、供电和产线组织参考。
  - 版本：2.9 系列。
- GTNH (900h) Base Tour/Review | HV/EV
  - https://www.youtube.com/watch?v=3R94hPn2HXg
  - 用途：HV/EV 基地分区和中段瓶颈对照。
  - 版本：通用基地参考，需与 2.9 配方分开。

### 阶段与产线

- The Ultimate Beginners Guide to CropsNH in GTNH 2.9
  - https://www.youtube.com/watch?v=bn5eXEXZ45w
  - 用途：CropsNH 属性、杂交、资源产出和自动化。
  - 版本：2.9 专用。
- An In-depth Guide / Look into GTNH's New CropsNH
  - https://www.youtube.com/watch?v=1psslJZs42M
  - 用途：CropsNH 机制和实际使用。
  - 版本：2.9 系列。
- Learning how to Automate our CropsNH Crops - Project Artemis Part Seven
  - https://www.youtube.com/watch?v=uLN0korYlw4
  - 用途：作物农场和产物自动化。
  - 版本：2.9 专用。
- Steam Age is EASIER than Ever! | GTNH 2.9 Beta
  - https://www.youtube.com/watch?v=CHqIxxF5gPQ
  - 用途：蒸汽时代机器和基地变化。
  - 版本：2.9 Beta，数值需复核。
- I Built All 8 Steam Multiblocks in GTNH 2.9
  - https://www.youtube.com/watch?v=_plKgSOqdUw
  - 用途：蒸汽多方块选型、并行和基地占用。
  - 版本：2.9 系列。
- The Ultimate Beginners Guide to the EV Age in GTNH
  - https://www.youtube.com/watch?v=-JLtY_-WXXA
  - 用途：EV 阶段路线和基地要求。
  - 版本：跨版本机制参考，需与 2.9 变更交叉核对。
- GTNH 2.9 Beta Speedrun, Day 3 - Mid-L(IV)e Crisis
  - https://www.youtube.com/watch?v=JDiW6er5jiY
  - 用途：中段加速路线和常见瓶颈。
  - 版本：2.9 Beta，不能直接作为最优路线。

### 矿产、铂线与装配线

- GTNH Ore Processing - An In-Depth Guide by HamCorp
  - https://www.youtube.com/watch?v=KTrNavXWHcs
  - 用途：通用矿物路线、副产物和机器组合。
  - 版本：跨版本机制参考，官方 Wiki 推荐视频。
- A Detailed Walkthrough for Platline (Platinum) in GTNH
  - https://www.youtube.com/watch?v=mUOCc-wxwnE
  - 用途：铂处理主循环、分支和贵金属产出。
  - 版本：跨版本机制参考，需按 2.9 配方核对。
- How to Automate the Assembly Line in GTNH
  - https://www.youtube.com/watch?v=nUO69RjOCcs
  - 用途：装配线自动化和输入顺序。
  - 版本：跨版本机制参考。
- GTNH S02E10: assembly line automation
  - https://www.youtube.com/watch?v=N_0ay7YLcdI
  - 用途：装配线自动化实例，官方 Wiki 视频页推荐。
  - 版本：跨版本机制参考。
- GTNHPlanner / base planning stream
  - https://www.youtube.com/watch?v=MH5cDd6u4Ag
  - 用途：产线规划、机器数量和基地空间准备。
  - 版本：2.9 RC，适合方法参考。

## 中文 B 站视频

说明：

- `290` 通常是视频作者对 2.9.0 的简称。
- 下列链接未使用 Extra Nerf。
- B 站标题和简介可能随作者修改，正式回答前仍需核对视频评论区置顶和简介。

### 正式版流程

- 【GTNH2.9.0正式版流程#1】石器时代和一些准备工作
  - https://www.bilibili.com/video/BV1YHWZ62EQC/
- 【GTNH2.9.0正式版流程#2】告别饥饿，蒸汽大机器和炼钢
  - https://www.bilibili.com/video/BV1oAy4zcEaL/
- GTNH2.9纯原版全流程
  - https://www.bilibili.com/video/BV13gW469ELA/
- 【GTNH 2.9.0】第1阶-低压（LV）：微风聚能，电力初生
  - https://www.bilibili.com/video/BV14wsm6CETK/

### 基地、自动化与阶段产线

- GTNH-2.9.0自动化攻略：柴油、太阳能级硅、硫酸、乙烯（MV）
  - https://www.bilibili.com/video/BV1zDxf6YEhi/
- GTNH-蒸汽矿物处理、矿物获取与储备（290产线全家桶006）
  - https://www.bilibili.com/video/BV1nrub6gEJx/
- GTNH-LV农场Crops作物推荐及处理简析（290产线全家桶009）
  - https://www.bilibili.com/video/BV1WAuG6wEM5/
- GTNH-MV蒸汽供应与自动化，品鉴GT大锅炉（290产线全家桶016）
  - https://www.bilibili.com/video/BV1sPbi6EEiZ/
- 【GTNH教程篇】EV前期AE布局分享
  - https://www.bilibili.com/video/BV175W26XEgP/
- 【GTNH290b3】15分钟带你看完IV：木化、化工、铂处理、魔法、装配线
  - https://www.bilibili.com/video/BV1b1sB6pERV/
- 【GTNH2.9.0】压缩版熔融聚苯并咪唑（PBI）被动产线设计分享
  - https://www.bilibili.com/video/BV1CjyXz7E6S/
- 【GTNH】29x版本部分新多方块结构共用方案
  - https://www.bilibili.com/video/BV1xY316qEDw/
- GTNH-2.9.0自动化攻略：EV大厕所和HV电路板自动化
  - https://www.bilibili.com/video/BV1bp15zXETQ/
- GTNH多方块通用发配及输入隔离简介
  - https://www.bilibili.com/video/BV1mW816EEGc/
- GTNH大型强子对撞机 LHC 辅助束流蚀刻自动化
  - https://www.bilibili.com/video/BV1E61yzXEY1/
- GTNH 规划器中文汉化版：在游戏里画产线
  - https://www.bilibili.com/video/BV1rvWk6QEkZ/

## Reddit 社区经验

Reddit 原文可能因网络策略无法直接读取，以下仅作社区经验线索：

- Tips and tricks / “2.9 beta 有什么新老技巧”
  - https://www.reddit.com/r/GTNH/comments/1u2tw51/now_that_29_beta_is_in_full_swing_what_is_some/
  - 用途：CropsNH、多人基地、常见误区和早期自动化思路。
- GUIDE: How to transfer your base to the new 2.9.0 World
  - https://www.reddit.com/r/GTNH/comments/1xmu2wd/guide_how_to_transfer_your_base_to_the_new_290/
  - 用途：旧基地迁移和保留建筑。
- Current Progress After 52hrs of Gameplay on 2.9
  - https://www.reddit.com/r/GTNH/comments/1u0wwa8/current_progress_after_52hrs_of_gameplay_on_29/
  - 用途：52 小时进度参照，只适合比较阶段和基地规模。

## 结合基地实际情况的选源顺序

### 先收集玩家状态

1. 游戏版本和是否普通版。
2. 当前阶段及任务书卡点。
3. 基地已有机器、供电和最大瞬时耗电。
4. 燃料、矿石、化工、作物和 AE2 状态。
5. 当前瓶颈是资源、电力、空间、物流、任务前置还是不会搭机器。
6. 玩家希望提速、省电、省空间、自动化还是完成当前任务。

### 按阶段选择资料

| 阶段或问题 | 首选文字 | 首选视频 |
|---|---|---|
| 开局、蒸汽、基地分区 | Beginner Tips、2.9.0 变更日志、基地规划视频 | How to Plan Your Base、Steam Age is Easier、B 站正式版流程 |
| LV/MV 电力与石油 | Power Generation、Oil、中文工艺流程 | 2.9.0 MV 自动化攻略 |
| CropsNH 与作物资源 | CropsNH 官方 Wiki | Ultimate Beginners Guide to CropsNH |
| 矿物处理 | Ore Processing Concepts、中文矿物处理 | HamCorp Ore Processing |
| EV、AE2、钛 | Applied Energistics 2、Good Practices With AE、2.9 AE 变化 | EV 指南、EV 前期 AE 布局 |
| IV、铂线、装配线 | Platinum Line、Assembly Line、中文铂处理 | Platinum walkthrough、Assembly Line automation |
| 基地卡顿与物流 | Good Practices With AE、Flowcharts、调度理论 | GTNHPlanner、多方块发分与输入隔离 |
| 大型机器与终局 | 2.9.0 变更日志、具体机器 Wiki | Stargate Base Review、LHC 自动化 |

### 建议输出规则

回答基地问题时，至少包含：

```json
{
  "version": "2.9.0",
  "pack_mode": "normal",
  "observed_stage": "<玩家阶段>",
  "priority_action": "<优先动作>",
  "why_now": "<为什么这是当前瓶颈>",
  "base_checks": [
    "<供电>",
    "<资源>",
    "<空间>",
    "<物流>"
  ],
  "conditional_branches": [],
  "sources": [
    {
      "title": "<攻略或视频标题>",
      "url": "<链接>",
      "confidence": "A/B/C/D",
      "version_status": "2.9.0-specific / 2.9-series / evergreen / anecdote"
    }
  ],
  "needs_wiki_search": false,
  "needs_source_verification": false
}
```

如果玩家问题无法与上述任何机制或产线匹配：

```json
{
  "lookup_status": "miss",
  "needs_wiki_search": true,
  "wiki_search_query": "GTNH 2.9.0 <问题关键词> 机制 配方",
  "message": "现有攻略索引未覆盖该机制，将在 Wiki 上搜索"
}
```

