redis-server.exe / redis-cli.exe

来源：Redis 5.0.14.1 Windows 版（Microsoft Archive / tporadowski 构建），
取自 E:\PycharmProjects\traceable-kb-qa\.integration\redis\ 。

用途：仅供本机开发使用。scripts/start-redis.ps1 会优先使用本目录下的
redis-server.exe，使开发环境不再依赖其他项目的目录。

注意：
- 二进制不提交到 Git（见 .gitignore 的 runtime/ 条目）。
- 需要重新放置时，把 redis-server.exe 与 redis-cli.exe 复制到本目录即可。
- 生产环境请使用自行管理的 Redis 实例，不要使用本目录的程序。
