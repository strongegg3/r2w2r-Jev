"""Compare the released jewelry and its above-water control at synchronized times."""
import argparse
import json
from pathlib import Path
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('wet',type=Path)
parser.add_argument('empty',type=Path)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
wet=np.load(args.wet/'motion.npz'); empty=np.load(args.empty/'motion.npz')
if not np.array_equal(wet['time_s'],empty['time_s']):
    raise ValueError('Mismatched time samples')
t=wet['time_s']; x,y=np.meshgrid(wet['surface_x_m'],wet['surface_y_m'])
field=wet['surface_z_m']; control=empty['surface_z_m']
center=(abs(x)<.045)&(abs(y)<.048); far=(abs(x)>.08)&(abs(y)>.05)
treatment_median=np.median(field,axis=(1,2)); control_median=np.median(control,axis=(1,2))
d=(field-field[:1])-(control-control[:1])
before=(wet['xyz_m'][:,0,2]-.025)>np.max(field,axis=(1,2))
initial=np.median(field[0],axis=None)
head=wet['xyz_m'][:,0,2]; tail=np.max(wet['xyz_m'][:,1:,2],axis=1)
def last_below(a):
    above=np.flatnonzero(a>=initial)
    if len(above)==0: return 0.
    if above[-1]==len(t)-1: return None
    return float(t[above[-1]+1])
report=dict(simulated_frames=len(t), particle_count_wet=json.loads((args.wet/'physics-report.json').read_text())['gpu_water_particle_count'],
            matched_no_entry_control=True,control_peak_to_peak_median_water_height_m=float(np.ptp(control_median)),
            wet_peak_to_peak_median_water_height_m=float(np.ptp(treatment_median)),
            precontact_median_excursion_relative_control_m=float(np.max(abs(np.median(d[before],axis=(1,2))))),
            whole_tank_max_absolute_median_change_relative_control_m=float(np.max(abs(np.median(d,axis=(1,2))))),
            peak_local_rise_p95_relative_control_m=float(np.max(np.quantile(d[:,center],.95,axis=1))),
            max_far_field_median_change_relative_control_m=float(np.max(abs(np.median(d[:,far],axis=1)))),
            highest_chain_center_permanently_below_initial_surface_s=last_below(tail),
            pendant_center_permanently_below_initial_surface_s=last_below(head),
            final_pendant_center_below_initial_surface_m=float(initial-head[-1]),
            final_highest_chain_center_below_initial_surface_m=float(initial-tail[-1]))
report['passed_quiet_water_control']=bool(report['control_peak_to_peak_median_water_height_m']<.002 and
    report['precontact_median_excursion_relative_control_m']<.002 and report['wet_peak_to_peak_median_water_height_m']<.003)
args.out.write_text(json.dumps(report,indent=2))
print(json.dumps(report))
