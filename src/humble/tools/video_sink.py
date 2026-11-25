"""Read raw RGB from stdin and encode exactly one video frame per input frame."""
import sys
from fractions import Fraction
import av
import numpy as np


def main():
    destination,width,height,fps=sys.argv[1:];width,height,fps=map(int,(width,height,fps))
    size=width*height*3
    with av.open(destination,'w') as output:
        stream=output.add_stream('libx264',rate=fps);stream.width=width;stream.height=height
        stream.pix_fmt='yuv420p';stream.options={'crf':'18','preset':'fast','g':'10'}
        i=0
        while True:
            data=sys.stdin.buffer.read(size)
            if not data:break
            if len(data)!=size:raise ValueError('Truncated RGB frame')
            frame=av.VideoFrame.from_ndarray(np.frombuffer(data,np.uint8).reshape(height,width,3),format='rgb24')
            frame.pts=i;frame.time_base=Fraction(1,fps);i+=1
            for packet in stream.encode(frame):output.mux(packet)
        for packet in stream.encode():output.mux(packet)


if __name__=='__main__':main()
