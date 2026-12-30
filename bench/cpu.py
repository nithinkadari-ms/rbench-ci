import platform,subprocess,sys,os
def sh(c):
    try: return subprocess.run(c,shell=True,capture_output=True,text=True).stdout.strip()
    except Exception as e: return repr(e)
if sys.platform.startswith('linux'): print(sh("lscpu | grep -E 'Model name|^CPU\\(s\\)|L2|L3|Thread|Vendor|Stepping'")); print(sh("grep -m1 -E 'flags|Features' /proc/cpuinfo")); print(sh('free -m|head -2'))
elif os.name=='nt': print(sh('powershell -c "Get-CimInstance Win32_Processor | % { $_.Name; $_.NumberOfLogicalProcessors }"'))
else: print(sh('sysctl -n machdep.cpu.brand_string hw.ncpu hw.memsize'))
print(platform.platform())
