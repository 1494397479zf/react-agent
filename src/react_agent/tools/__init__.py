"""内置工具集：四个极简、正交的基础能力。

- ``read``  ：读文件
- ``write`` ：新建/覆盖文件
- ``edit``  ：局部精确替换
- ``bash``  ：执行 shell 命令

这四者足以组合出绝大多数任务——列目录、搜索、运行脚本都可以由 bash 完成，
无需为每种操作单独造工具。工具越少，模型的工具选择越稳定。
"""

from .filesystem import edit, read, write
from .shell import bash

__all__ = ["read", "write", "edit", "bash"]
