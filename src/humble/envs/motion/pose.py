"""Small SE(3) operations; all public poses are xyz + quaternion wxyz."""
import numpy as np
import mujoco


def unit_quaternion(value):
    """Normalize at SE(3) boundaries; never pass a zero/NaN rotation onward."""
    q=np.asarray(value,dtype=float)
    if q.shape!=(4,) or not np.isfinite(q).all():raise ValueError('Expected a finite quaternion[4]')
    scale=float(np.max(np.abs(q)))
    if scale==0:raise ValueError('A zero quaternion does not define an orientation')
    q=q/scale
    return q/np.linalg.norm(q)


def yaw_quat(yaw):
    return np.array([np.cos(yaw/2),0.,0.,np.sin(yaw/2)])


def yaw_pitch_quat(yaw,pitch):
    q=np.empty(4);mujoco.mju_mulQuat(q,yaw_quat(yaw),np.array([np.cos(pitch/2),0,np.sin(pitch/2),0]))
    return q


def rotation_quat(vector):
    vector=np.asarray(vector,float);angle=np.linalg.norm(vector)
    return np.r_[np.cos(angle/2),vector*(np.sin(angle/2)/angle if angle>1e-9 else .5)]


def yaw_of(q):
    w,x,y,z=q
    return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))


def wrap(x):
    return np.arctan2(np.sin(x),np.cos(x))


def matrix(q):
    out=np.empty(9);mujoco.mju_quat2Mat(out,np.asarray(q,dtype=float))
    return out.reshape(3,3)


def quaternion(R):
    q=np.empty(4);mujoco.mju_mat2Quat(q,np.asarray(R,dtype=float).reshape(9))
    return q


def pose(position,quat=None):
    return np.r_[position,[1.,0.,0.,0.] if quat is None else unit_quaternion(quat)]


def compose(a,b):
    q=np.empty(4);mujoco.mju_mulQuat(q,unit_quaternion(a[3:]),unit_quaternion(b[3:]))
    return pose(a[:3]+matrix(a[3:])@b[:3],q)


def relative(parent,child):
    """Child pose expressed in the parent frame, including relative orientation."""
    inverse=unit_quaternion(parent[3:])*np.array([1,-1,-1,-1])
    q=np.empty(4);mujoco.mju_mulQuat(q,inverse,unit_quaternion(child[3:]))
    return pose(matrix(parent[3:]).T@(child[:3]-parent[:3]),q)


def orientation_error(target,current):
    local=np.empty(3);mujoco.mju_subQuat(local,target,current)
    return matrix(current)@local


def interpolate(a,b,u):
    """Shortest-path quaternion interpolation, without Euler interpolation."""
    if not np.isfinite(u):raise ValueError('Expected a finite interpolation weight')
    u=float(np.clip(u,0,1));p=unit_quaternion(a[3:]);q=unit_quaternion(b[3:])
    if p@q<0:q=-q
    theta=np.arccos(np.clip(p@q,-1,1))
    r=(1-u)*p+u*q if theta<1e-5 else (np.sin((1-u)*theta)*p+np.sin(u*theta)*q)/np.sin(theta)
    return pose((1-u)*a[:3]+u*b[:3],r)


def smoothstep(u):
    u=np.clip(u,0,1)
    return u*u*u*(10+u*(-15+6*u))


def quaternion_of_site(data,site):
    q=np.empty(4);mujoco.mju_mat2Quat(q,data.site_xmat[site])
    return q

