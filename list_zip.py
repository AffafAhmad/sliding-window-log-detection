import zipfile, sys
z = zipfile.ZipFile(sys.argv[1])
infos = [i for i in z.infolist() if not i.is_dir()]
print("== label files ==")
for i in infos:
    n = i.filename.lower()
    if n.startswith("labels/") or "/labels/" in n:
        print(f"{i.file_size/1e3:10.1f} KB  {i.filename}")
g = [i for i in infos if "gather/" in i.filename.lower()]
print("\n== 40 largest gather files ==")
for i in sorted(g, key=lambda i: -i.file_size)[:40]:
    print(f"{i.file_size/1e6:10.2f} MB  {i.filename}")
print("\n== paths containing apache / access / horde ==")
for i in g:
    n = i.filename.lower()
    if any(k in n for k in ("apache", "access", "horde")):
        print(f"{i.file_size/1e6:10.3f} MB  {i.filename}")
