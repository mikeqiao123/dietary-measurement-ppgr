import ctypes as C, pandas as pd, pathlib, re
L=C.CDLL('libfreexl.so')
class V(C.Union):_fields_=[('i',C.c_int),('d',C.c_double),('s',C.c_char_p)]
class Cell(C.Structure):_fields_=[('t',C.c_ubyte),('v',V)]
def read_xls(p):
 h=C.c_void_p(); assert L.freexl_open(str(p).encode(),C.byref(h))==0,p
 try:
  assert L.freexl_select_active_worksheet(h,0)==0
  nr=C.c_uint();nc=C.c_ushort();assert L.freexl_worksheet_dimensions(h,C.byref(nr),C.byref(nc))==0
  a=[];v=Cell()
  for r in range(nr.value):
   row=[]
   for c in range(nc.value):
    rc=L.freexl_get_cell_value(h,r,c,C.byref(v));assert rc==0,(p,r,c,rc)
    row.append(None if v.t==101 else v.v.i if v.t==102 else v.v.d if v.t==103 else v.v.s.decode('utf8') if v.v.s else None)
   a.append(row)
  return pd.DataFrame(a[1:],columns=a[0])
 finally:L.freexl_close(h)
def read_all(root):
 frames=[]
 for p in sorted(root.glob('Shanghai_T?DM/*')):
  if p.suffix not in ['.xls','.xlsx']:continue
  d=read_xls(p) if p.suffix=='.xls' else pd.read_excel(p)
  if 'Date' not in d: raise ValueError((p,d.columns))
  d['source']=p.stem;d['clinical_id']=p.stem.split('_')[0];frames.append(d)
 return pd.concat(frames,ignore_index=True)
if __name__=='__main__':
 d=read_all(pathlib.Path('.'));print(d.shape,d.source.nunique(),d.columns.tolist());print(d[['Date','CGM (mg / dl)','Dietary intake']].dropna(subset=['Dietary intake']).sample(15,random_state=2).to_string(index=False));d.to_pickle('clinical.pkl')
