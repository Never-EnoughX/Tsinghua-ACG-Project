"""Reproduce the final two-camera cut, its diagnostic close-ups and decoded-frame checks."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys


HERE=Path(__file__).resolve().parent


def blender(exe,script,options=()):
    command=[exe,"-b","--factory-startup","--python-exit-code","1","-P",str(HERE/script)]
    if options:
        command+=["--",*map(str,options)]
    subprocess.run(command,check=True,cwd=HERE)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender",default="blender",help="Blender 5.2 executable path")
    args=parser.parse_args()
    for angle,folder,states in (("film","release-low",range(114)),
                                ("vessel","release-low-wide",range(114,144))):
        settings=["--width",1280,"--samples",40,"--angle",angle,"--work-label",folder,"--frames"]
        for start in range(0,len(states),10):
            batch=states[start:start+10]
            try:
                blender(args.blender,"render_entry.py",[*settings,*batch])
            except subprocess.CalledProcessError:
                for i in batch:
                    blender(args.blender,"render_entry.py",[*settings,i])
    for angle,i,folder,name in (("film",33,"low-final-deep","entry-submerged-1080p.png"),
                                ("splash",28,"low-frozen-splash","entry-splash-1080p.png"),
                                ("legs",64,"low-frozen-legs","entry-legs-waterline-1080p.png"),
                                ("vessel",136,"low-frozen-vessel","entry-clear-tank-1080p.png")):
        blender(args.blender,"render_entry.py",["--width",1920,"--samples",64,"--angle",angle,
                                               "--frames",i,"--work-label",folder])
        shutil.copyfile(HERE/".render_work"/folder/f"frame_{i:04d}.png",HERE/name)
    blender(args.blender,"assemble_views.py")
    blender(args.blender,"validate_playback.py")
    subprocess.run([sys.executable,str(HERE/"measure_film.py")],cwd=HERE,check=True)


if __name__=="__main__":
    main()
