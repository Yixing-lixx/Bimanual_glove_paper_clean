"""python -m glove_console [collect | train | control]: start one page, or list them."""

import sys

PAGES = {'collect': ('① 采集', 8765), 'train': ('② 训练', 8766), 'control': ('③ 控制', 8767)}

if len(sys.argv) > 1 and sys.argv[1] in PAGES:
    page = sys.argv.pop(1)
    main = __import__(f'glove_console.{page}', fromlist=['main']).main
    main()
else:
    print('气动手套控制台：三个页面，各用一个命令启动（在仓库根目录下）')
    for page, (name, port) in PAGES.items():
        print(f'  .venv\\Scripts\\python -m glove_console.{page:<8}  {name}  http://127.0.0.1:{port}')
    print('采集和控制都用摄像头，不能同时开；训练页可以和它们同时开。')
