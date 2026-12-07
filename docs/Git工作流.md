# Git 工作流（正式约定 · 2026-12-07 生效）

> 背景：多条对话共用一个工作目录，同时改文件时，一个对话的 git add -A 会把另一个对话的半成品一起提交。
> 本约定解决两件事：**改动有记录可回看**、**并行对话物理隔离**。

## 0. 速查

| 你要做的事 | 走法 |
| --- | --- |
| 改文档、进度日志、小参数 | 直接 main 提交 |
| 交付一个阶段的代码 | worktree + 分支 + PR，squash 合并 |
| 改 code/common/ 公共库 | worktree + 分支 + PR |
| 比赛前一周改 bug | 直接 main，别折腾 |

## 1. 三种做法的取舍

| 做法 | 隔离并发写 | 改动可回看 | 成本 |
| --- | --- | --- | --- |
| 全在 main 直提 | ❌ 会互相混 | 靠 commit 历史 | 最低 |
| 分支 + PR（同一目录） | ❌ 目录还是同一个 | ✅ PR 里有 diff 和说明 | 中 |
| **worktree + 分支 + PR** | ✅ 物理隔离 | ✅ | 中偏高 |

关键：**PR 本身不隔离文件夹**，要解决「两条对话同时改」必须用 worktree。

## 2. 标准流程（一条命令一步）

    # 1. 开独立目录 + 新分支（在仓库根目录执行）
    git worktree add ../工创赛-阶段3 -b 阶段3-颜色识别

    # 2. 在 ../工创赛-阶段3 里开发、跑验收、提交
    git add -A
    git commit -m "阶段3: HSV 颜色识别基线"

    # 3. 推分支、开 PR
    git push -u origin 阶段3-颜色识别
    gh pr create --title "阶段3: 颜色识别基线" --body-file pr_body.md

    # 4. 自己看一遍 diff，然后 squash 合并、删分支
    gh pr merge --squash --delete-branch

    # 5. 回主目录收尾
    cd 主目录
    git pull
    git worktree remove ../工创赛-阶段3

在 DSH 里更省事：直接让对话调 create_worktree，它会自动建目录、切分支、把会话工作目录指过去。

## 3. PR 正文模板

模板在 .github/pull_request_template.md，三行就够：

    ## 做了什么
    ## 怎么验证的
    ## 风险 / 遗留

写清楚「跑过什么命令、看到什么数字」，比写长篇设计说明有用。

## 4. 什么时候不要用 PR

- 比赛前一两天改参数、修 bug：直接 main，回滚用 git revert。
- 只改文档：直接 main。
- 两个人要同时改同一段代码：那是设计问题，先拆模块。

## 5. 和现有约定的衔接

- 提交信息继续用 阶段N: 做了什么。
- 进度日志照写（docs/进度日志.md），PR 替代不了它——别的对话不会去翻 PR。
- 合并一律 **squash**，保持 main 一条线，git log 才读得下去。

## 6. 约定生效后第一次实践

就是这次：本文件、AGENTS.md 第 9 节、PR 模板，全部在 worktree 里改，走 PR 合并进 main。