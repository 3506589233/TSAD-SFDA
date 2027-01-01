"""TS18: reject historical endpoint reuse above the locked MAE limit."""
import job,engine_b as E,numpy as np
original=E.resolve_endpoint
save=E._write_unit_outputs
def resolve(combo,rerun,old,tol):
 k=E.REUSED_ENDPOINTS.get(combo)
 if k:
  diff=np.abs(rerun-old[k]);v=float(diff.mean())
  if np.isfinite(v) and v>tol:
   return rerun,dict(endpoint_reused=False,old_endpoint_key=k,reuse_mae=v,reuse_max_abs=float(diff.max()),reuse_tolerance_mae=tol,reuse_old_sha256=E.array_sha256(old[k]),rerun_sha256=E.array_sha256(rerun))
 return original(combo,rerun,old,tol)
def write(*a,**kw):
 for row in kw['snapshot_rows']:
  row['endpoint_reused']=kw['meta']['combos'][row['combo']].get('endpoint_reused',False)
 return save(*a,**kw)
E.resolve_endpoint=resolve
E._write_unit_outputs=write
job.main()
