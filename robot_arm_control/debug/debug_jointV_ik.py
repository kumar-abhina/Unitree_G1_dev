#!/usr/bin/env python3
"""
debug_ik_roundtrip_colour.py  (v3 – terminal-safe, prints saved on exit)

•   live FK   → TL/TR
•   IK(TL,TR) → q_ik
•   FK(q_ik)  → TLik/TRik

Keys
────
 s … save snapshot
 t … list snapshots while running
 q … quit (prints snapshots on exit)
"""
from __future__ import annotations
import os, sys, time, math, queue, threading, select, termios, tty, atexit
from  typing import Dict, List, Tuple

import numpy as np
import pinocchio as pin

from robot_arm_ik import G1_29_ArmIK
from robot_arm    import G1_29_ArmController

# ────────── ANSI helpers ────────────────────────────────────────────
BOLD="\033[1m"; RESET="\033[0m"
FG={"g":"\033[92m","y":"\033[93m","b":"\033[94m"}

# ────────── raw-terminal context (POSIX) ────────────────────────────
class RawTerminal:
    """Context-manager that puts stdin into raw 1-char mode."""
    def __enter__(self):
        self.fd=sys.stdin.fileno()
        self.old=termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self
    def __exit__(self,exc_type,exc,val):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

def kb_listener(q:queue.Queue[str], stop:threading.Event)->None:
    """Push single chars into `q` until stop is set."""
    with RawTerminal():
        fd=sys.stdin.fileno()
        while not stop.is_set():
            r,_,_=select.select([fd],[],[],0.05)
            if r:
                ch=sys.stdin.read(1).lower()
                q.put(ch)
                if ch=="q": break

# ────────── misc helpers ────────────────────────────────────────────
def rpy_deg(R:np.ndarray)->Tuple[float,float,float]:
    return tuple(map(math.degrees, pin.rpy.matrixToRpy(R)))

def fmt_vec(v:np.ndarray,tol=1e-4)->str:
    return "["+" ".join(" 0.000" if abs(x)<tol else f"{x:+.3f}" for x in v)+"]"

def pose_parts(T:np.ndarray):
    return T[:3,3].copy(), rpy_deg(T[:3,:3])

def pose_str(T:np.ndarray)->str:
    xyz,rpy = pose_parts(T)
    return (f"xyz=({xyz[0]: .3f} {xyz[1]: .3f} {xyz[2]: .3f})  "
            f"rpy=({rpy[0]:6.1f} {rpy[1]:6.1f} {rpy[2]:6.1f})°")

# ────────── main ────────────────────────────────────────────────────
def main()->None:
    ik, ctrl = G1_29_ArmIK(Unit_Test=True), G1_29_ArmController()
    ctrl.ramp_weight_up();                       # take control
    atexit.register(lambda: ctrl.ramp_weight_down(step=0.01,dt=0.02))

    key_q:queue.Queue[str]=queue.Queue()
    stop_evt = threading.Event()
    threading.Thread(target=kb_listener,args=(key_q,stop_evt),daemon=True).start()

    saved:List[Dict]=[]
    PRINT_DT = 0.01
    last_time = 0.0

    try:
        while True:
            q_now = ctrl.get_current_dual_arm_q()
            ctrl.ctrl_dual_arm(q_now, np.zeros_like(q_now))

            t=time.time()
            if t-last_time >= PRINT_DT:
                last_time = t

                TL = ik.get_end_effector_pose("left", q_now)
                TR = ik.get_end_effector_pose("right",q_now)
                q_ik,_ = ik.solve_ik(TL,TR,q_now,np.zeros_like(q_now))
                TLik = ik.get_end_effector_pose("left", q_ik)
                TRik = ik.get_end_effector_pose("right",q_ik)

                os.system("clear")
                print(f"{BOLD}{FG['g']}Live FK L{RESET}  {pose_str(TL)}")
                print(f"{BOLD}{FG['g']}Live FK R{RESET}  {pose_str(TR)}")
                print(f"{BOLD}{FG['b']}FK(q_ik) L{RESET} {pose_str(TLik)}")
                print(f"{BOLD}{FG['b']}FK(q_ik) R{RESET} {pose_str(TRik)}\n")

                q_err = q_now - q_ik
                print(f"{BOLD}q_now L{RESET}",fmt_vec(q_now[:7]),
                      "| R",fmt_vec(q_now[7:]))
                print(f"{BOLD}q_ik  L{RESET}",fmt_vec(q_ik[:7]),
                      "| R",fmt_vec(q_ik[7:]))
                print(f"{BOLD}Δq    L{RESET}",fmt_vec(q_err[:7]),
                      "| R",fmt_vec(q_err[7:]))
                print("\n[s] save   [t] list   [q] quit")

            # handle keystrokes
            while not key_q.empty():
                k=key_q.get_nowait()
                if k=="s":
                    saved.append({
                        "q_now":q_now.copy(),
                        "TL":pose_parts(TL),
                        "TR":pose_parts(TR),
                        "q_ik":q_ik.copy(),
                        "TLik":pose_parts(TLik),
                        "TRik":pose_parts(TRik)
                    })
                    print(f"{FG['y']}saved #{len(saved)}{RESET}")
                elif k=="t":
                    print(f"\n{BOLD}── saved ({len(saved)}) ──{RESET}")
                    for i,s in enumerate(saved,1):
                        print(f"#{i:02d}  L xyz {s['TL'][0]} rpy {s['TL'][1]} | "
                              f"R xyz {s['TR'][0]} rpy {s['TR'][1]}")
                    input("\n<enter> …")
                elif k=="q":
                    raise KeyboardInterrupt
            time.sleep(0.01)

    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()          # stop keyboard thread
        ctrl.ramp_weight_down(step=0.01,dt=0.02)
        os.system("clear")
        print(f"{BOLD}Exiting – {len(saved)} snapshot(s) stored{RESET}\n")
        for i,s in enumerate(saved,1):
            print(f"#{i:02d}")
            print(" q_now :",fmt_vec(s['q_now']))
            print(" TL    :",s['TL'])
            print(" TR    :",s['TR'])
            print(" q_ik  :",fmt_vec(s['q_ik']))
            print(" TL_ik :",s['TLik'])
            print(" TR_ik :",s['TRik'])
            print()

if __name__=="__main__":
    main()
