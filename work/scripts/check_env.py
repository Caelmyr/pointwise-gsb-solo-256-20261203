import sys
sys.path.insert(0, '/workspace/work/scripts')
import _bootstrap  # noqa
import numpy, scipy, flask, PIL
import quenchmap
print('ok', numpy.__version__, scipy.__version__, flask.__version__, quenchmap.__name__)
print(sys.path[:4])
