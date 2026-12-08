import subprocess, os, glob, shutil, nnunetv2
os.makedirs("/content/code", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/code.tgz", "-C", "/content/code"], check=True)
dst = os.path.join(os.path.dirname(nnunetv2.__file__), "training/nnUNetTrainer/variants/sheet")
os.makedirs(dst, exist_ok=True)
for f in glob.glob("/content/code/shims/*.py"):
    shutil.copy(f, dst)
print(sorted(os.listdir(dst)))
r = subprocess.run(["python", "-c", "from nnunetv2.utilities.find_class_by_name import recursive_find_python_class as f; import nnunetv2, os; "
                    "p=os.path.join(nnunetv2.__path__[0],'training','nnUNetTrainer'); "
                    "print([f(p, n, 'nnunetv2.training.nnUNetTrainer').__name__ for n in ('nnUNetTrainerSheetSSL','nnUNetTrainerSheetGap','nnUNetTrainerSheetSqueeze','nnUNetTrainerSheetGeo')])"],
                   capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "/content/code"})
print(r.stdout[-800:], r.stderr[-1500:])
