"""Extract ONLY what we need from a huge AIT zip (no full unpack).
  python extract_ait_subset.py "F:\\Semester 7\\DAA\\ait\\russellmitchell_no-pcaps.zip" "F:\\Semester 7\\DAA\\ait_extracted\\russellmitchell"
Keeps: every file under labels/ ; under gather/*/logs/ : auth.log*, *access.log* (Apache + horde); attacks.log; dataset.yml; servers.yml.
"""
import sys, os, zipfile
src, out = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(src); n = tot = 0; nested = []
for info in z.infolist():
    low = info.filename.lower(); parts = low.split("/"); base = parts[-1]
    if low.endswith(".zip"): nested.append(info.filename)
    if info.is_dir(): continue
    keep = False
    if "labels" in parts[:2]: keep = True
    elif "gather" in parts[:2] and "logs" in parts and ("auth.log" in base or "access.log" in base): keep = True
    elif base in ("attacks.log", "dataset.yml", "servers.yml"): keep = True
    if not keep: continue
    z.extract(info, out); n += 1; tot += info.file_size
    print(f"{info.file_size/1e6:9.3f} MB  {info.filename}")
print(f"\nextracted {n} files, {tot/1e6:.1f} MB total -> {out}")
if nested: print("NOTE: archive also contains nested zips (ignored; they are testbed provisioning files).")
if n == 0: print("WARNING: nothing matched; send me the output of list_zip.py")
