"""Run the existing fixed R15 scorer as one BelowNormal, CPU-only process."""
import runpy
import sys
from r17_astra_cpu import constrain

if __name__=='__main__':
    constrain()
    sys.argv[0]='r15_score.py'
    runpy.run_path('r15_score.py',run_name='__main__')
