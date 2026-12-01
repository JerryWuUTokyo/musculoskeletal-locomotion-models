"""Include the native active muscle force-velocity derivative in Warp's implicit solve."""
from importlib.metadata import version

import warp as wp
from mujoco_warp._src import derivative, util_misc
from mujoco_warp._src.types import DisableBit, GainType, vec10

wp.set_module_options({"enable_backward":False})
_strength=1.
_scalars={}


@wp.kernel
def muscle_velocity_term(dt:wp.array1d[float],types:wp.array1d[int],actadr:wp.array1d[int],
                         prm:wp.array2d[vec10],lengthrange:wp.array2d[wp.vec2],acc0:wp.array2d[float],
                         length:wp.array2d[float],velocity:wp.array2d[float],act:wp.array2d[float],
                         limited:wp.array1d[bool],limits:wp.array2d[wp.vec2],force:wp.array2d[float],
                         fraction:wp.array1d[float],term:wp.array2d[float]):
    w,i=wp.tid()
    term[w,i]=0.
    if types[i]!=GainType.MUSCLE:
        return
    if limited[i]:
        bound=limits[w%limits.shape[0],i]
        if force[w,i]<=bound[0] or force[w,i]>=bound[1]:
            return
    p=prm[w%prm.shape[0],i]
    span=lengthrange[w%lengthrange.shape[0],i]
    optimal=(span[1]-span[0])/wp.max(1.e-15,p[1]-p[0])
    speed_scale=wp.max(1.e-15,optimal*p[6])
    normalized=p[0]+(length[w,i]-span[0])/wp.max(1.e-15,optimal)
    v=velocity[w,i]/speed_scale
    y=p[8]-1.
    slope=float(0.)
    if v>-1. and v<=0.:
        slope=2.*(v+1.)
    elif v>0. and v<y:
        slope=2.*(y-v)/wp.max(1.e-15,y)
    maximum=p[2]
    if maximum<0.:
        maximum=p[3]/wp.max(1.e-15,acc0[w%acc0.shape[0],i])
    # The sparse destination already contains M - dt*dF/dv for the other forces.
    term[w,i]=fraction[0]*dt[w%dt.shape[0]]*act[w,actadr[i]]*maximum*util_misc.muscle_gain_length(normalized,p[4],p[5])*slope/speed_scale


def set_training_fraction(fraction):
    global _strength
    if not 0.<=fraction<=1.:
        raise ValueError("Fraction must be between zero and one")
    _strength=fraction
    for scalar in _scalars.values():
        scalar.fill_(fraction)


def install(allowed_versions=("3.12.0",)):
    if getattr(derivative.deriv_smooth_vel,"native_muscle_term",False):
        return
    if version("mujoco-warp") not in allowed_versions:
        raise ValueError("Unsupported MuJoCo Warp build for the project-local implicit derivative")
    default=derivative.deriv_smooth_vel
    def with_muscles(m,d,out):
        default(m,d,out)
        if not m.nu or m.opt.disableflags & DisableBit.ACTUATION:
            return
        device=str(d.act.device)
        if device not in _scalars:
            _scalars[device]=wp.full(1,_strength,dtype=float,device=d.act.device)
        term=wp.empty((d.nworld,m.nu),dtype=float)
        wp.launch(muscle_velocity_term,dim=(d.nworld,m.nu),
                  inputs=[m.opt.timestep,m.actuator_gaintype,m.actuator_actadr,m.actuator_gainprm,m.actuator_lengthrange,
                          m.actuator_acc0,d.actuator_length,d.actuator_velocity,d.act,m.actuator_forcelimited,
                          m.actuator_forcerange,d.actuator_force,_scalars[device]],outputs=[term])
        wp.launch(derivative._qderiv_actuator_passive_actuation_sparse,dim=(d.nworld,m.nu),
                  inputs=[m.M_elemid,d.moment_rownnz,d.moment_rowadr,d.moment_colind,d.actuator_moment,term],outputs=[out])
    with_muscles.native_muscle_term=True
    derivative.deriv_smooth_vel=with_muscles
