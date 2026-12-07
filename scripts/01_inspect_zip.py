from remotezip import RemoteZip

url = "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"

with RemoteZip(url) as z:
    names = z.namelist()
    print(len(names))
    print(names[:15])