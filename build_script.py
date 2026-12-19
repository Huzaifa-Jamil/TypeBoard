import sys
sys.path.insert(0, '.')
from tools.build_windows import build_main
build_main('--skip-tests', '--skip-validation')
