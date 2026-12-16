from pathlib import Path
import concurrent.futures as cf, subprocess,struct,zipfile,io,zlib,csv
scenes=["ai_003_007","ai_008_005","ai_010_003","ai_010_004","ai_022_001","ai_035_005"]
def get(url,span,limit):
    return subprocess.check_output(['curl','-fsSL','--retry','3','--retry-all-errors','--max-time','60','--max-filesize',str(limit),'-r',span,url])
def fetch(scene):
    url='https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/'+scene+'.zip'
    out=Path('transfer')/scene
    out.mkdir(parents=True,exist_ok=True)
    idx=out/'index'
    if not idx.exists():
        b=get(url,'-65536',65536)
        pos=b.rfind(b'PK\x05\x06')
        size,off=struct.unpack_from('<II',b,pos+12)
        big=b[pos-20:pos-16]==b'PK\x06\x07'
        if big:size,off=struct.unpack_from('<QQ',b,pos-36)
        q=bytearray(get(url,str(off)+'-',size+1024))
        if big:
            struct.pack_into('<Q',q,size+48,0)
            struct.pack_into('<Q',q,size+64,size)
        else:struct.pack_into('<I',q,size+16,0)
        idx.write_bytes(q)
    b=bytearray(idx.read_bytes())
    if b[-98:-94]==b'PK\x06\x06':struct.pack_into('<Q',b,len(b)-50,0)
    z=zipfile.ZipFile(io.BytesIO(b))
    for i in (0,45,90):
        for fmt,field in [('final_preview','tonemap.jpg'),('geometry_hdf5','normal_cam.hdf5'),('geometry_hdf5','depth_meters.hdf5'),('final_hdf5','diffuse_reflectance.hdf5'),('final_hdf5','diffuse_illumination.hdf5')]:
            name=f'frame.{i:04}.{field}'
            e=z.getinfo(f'{scene}/images/scene_cam_00_{fmt}/{name}')
            dst=out/name
            if dst.exists() and zlib.crc32(dst.read_bytes())==e.CRC:continue
            start=e.header_offset
            b=get(url,f'{start}-{start+e.compress_size+511}',e.compress_size+512)
            pos=30+sum(struct.unpack_from('<HH',b,26))
            data=b[pos:pos+e.compress_size]
            if e.compress_type==8:data=zlib.decompress(data,-15)
            assert zlib.crc32(data)==e.CRC
            dst.write_bytes(data)
            print(scene,name,flush=True)
if __name__=='__main__':
    with cf.ThreadPoolExecutor(6) as pool:list(pool.map(fetch,scenes))
