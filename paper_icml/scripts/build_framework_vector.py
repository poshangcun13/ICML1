"""Build the blue, typeset manuscript overview (Figure 1).

Run with Python 3.12, PyMuPDF, fontTools, NumPy and Times New Roman.
No preview PNG
is used. Only the four original stimulus JPEGs are embedded as bitmaps.
"""
from pathlib import Path
from zipfile import ZipFile
import argparse
import json
import math
import os
import re

import numpy as np
import pymupdf as pdf

PAPER = Path(__file__).resolve().parents[1]
OUT = PAPER / 'figures' / 'framework'
W,H = 1628,966
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--paper',type=Path,default=PAPER)
parser.add_argument('--out',type=Path,default=OUT)
parser.add_argument('--fonts',type=Path,required=True, help='Directory with the four Times New Roman TTF faces')
args=parser.parse_args()
paper=args.paper.resolve()
out=args.out.resolve()
out.mkdir(parents=True,exist_ok=True)
root=paper.parent
base=root/'research/rsvp_benchmark/results'
data=json.loads((paper/'figures/eeg_evidence/plotted_values.json').read_text('utf-8'))['real_fixed_gallery']
assert data['gallery_ids']==[0,58,74,174] and data['channel']=='Oz'
assert data['anchor_column']=='A' and data['subject']=='sub-01'
with ZipFile(root/'datasets/THINGS-EEG2_NEMAR_v1.1.1/stimuli/test_images.zip') as archive:
    ships=[archive.read(q) for q in data['stimulus_members']]
assert all(q[:2]==b'\xff\xd8' for q in ships)
with np.load(base/'neurodisc_benchmark_data_v1/sub-01.npz') as z:
    traces=z['official1'][data['score_draw'],data['gallery_ids'],1,:].astype(float)
cosine,central,raw,fused=[np.array(data[key]) for key in ('cosine','center','raw_scores','fused_scores')]
np.testing.assert_allclose((cosine.sum(axis=1)-np.diag(cosine))/3,central)
np.testing.assert_allclose(raw+(central-central.mean())/central.std(),fused,atol=1e-6)
assert list(raw.argmax(1))==[1,3,2,3] and list(fused.argmax(1))==[1,0,2,0]
match=re.search(r'THINGS-EEG2 & 4 & ([+-][\d.]+) \[[^\]]+\] & ([+-][\d.]+)',(paper/'tables/reversal.tex').read_text('utf-8'))
gains=[float(match.group(i)) for i in (1,2)]
assert gains==[24.35,-13.56]
# Match the 8-way weight solver illustrated in (b), distinct from the example in (a).
with np.load(base/'gallery_tail_external_things_8/official_8.npz') as z:
    probs=z['probabilities']
    idx=z['groups']
    assert len(idx)==922 and idx.shape[1]==8 and float(z['uniform_mass'])==0
    assert np.allclose(z['target_weights'],1/8)
    assert np.allclose(np.bincount(idx.ravel(),weights=np.repeat(probs,8)),8/200,atol=1e-8)
    weights=np.sort(probs)[::-1]
    idx=idx[np.argsort(-probs)]

# All positions use the original reference canvas, with a top-left origin.
doc=pdf.open()
page=doc.new_page(width=W,height=H)
styles={}
for key,file in [('R','times'),('B','timesbd'),('I','timesi'),('M','timesbi')]:
    fontfile=str(args.fonts/(file+'.ttf'))
    styles[key]=pdf.Font(fontfile=fontfile)
    page.insert_font(fontname='TNR'+key,fontfile=fontfile)

black='101316'; ink='080C10'; white='FFFFFF'; grey='E7ECEE'
blue='216FAE'; strong='095999'; blue2='6DB7E3'; pale='D7ECFB'; sky='ACD7F4'
green='98CB71'; sage='E2F1D3'; orange='F78921'; apricot='FFB470'; teal='64BFB9'
gold='FFE192'; edges='323638'

def rgb(c):
    if c is None:return None
    return tuple(v/255 for v in bytes.fromhex(c))
def tint(c1,c2,t):
    return ''.join('%02x'%round(a+(b-a)*min(1,max(0,t))) for a,b in zip(bytes.fromhex(c1),bytes.fromhex(c2)))
def finish(sh,lc=ink,lw=2,fc=None,dash=None,close=False,rounded=False):
    sh.finish(color=rgb(lc),fill=rgb(fc),width=lw if lc else 0,closePath=close,
              lineJoin=int(rounded),lineCap=int(rounded),dashes=dash)
    sh.commit()
def box(x,y,w,h,fill=white,col=ink,lw=1.9,r=0,dash=None):
    assert w>0 and h>0
    sh=page.new_shape()
    sh.draw_rect((x,y,x+w,y+h),radius=min(r/min(w,h),.49) if r else None)
    finish(sh,col,lw,fill,dash,True)
def stroke(pts,lw=2,c=ink,fill=None,rounded=False,dash=None):
    sh=page.new_shape()
    sh.draw_polyline(pts)
    finish(sh,c,lw,fill,dash,fill is not None,rounded)
def line(x0,y0,x1,y1,lw=2,c=ink,dash=None):
    stroke([(x0,y0),(x1,y1)],lw,c,dash=dash)
def dot(x,y,r,fill=white,col=ink,lw=1.7):
    sh=page.new_shape()
    sh.draw_circle((x,y),r)
    finish(sh,col,lw,fill,close=True)
def curve(pts,lw=2,c=ink):
    sh=page.new_shape()
    sh.draw_bezier(*pts)
    finish(sh,c,lw)
def arrow(pts,lw=2.3,tip=10,c=ink):
    (a,b),(x,y)=pts[-2:]
    k=tip/math.hypot(x-a,y-b)
    u,v=k*(x-a),k*(y-b)
    stroke(pts[:-1]+[(x-u*.8,y-v*.8)],lw,c)
    stroke([(x,y),(x-u+.49*v,y-v-.49*u),(x-u-.49*v,y-v+.49*u)],.55,c,c)
def right(x0,x1,y,lw=2.25,tip=10):
    arrow([(x0,y),(x1,y)],lw,tip)
def text(x,y,s,sz=22,f='B',col=ink,fit=None,align='center',rot=0):
    ft=styles[f]
    assert all(ft.has_glyph(ord(ch)) for ch in s),s
    length=ft.text_length(s,fontsize=sz)
    if fit and length>fit:
        sz=sz*fit/length
        length=fit
    dx={'left':0,'center':.5,'right':1}[align]*length
    pos=(x-dx,y+.318*sz) if not rot else (x+.318*sz,y+dx)
    page.insert_text(pos,s,fontsize=sz,fontname='TNR'+f,color=rgb(col),rotate=rot)
def sub(x,y,t,ind,sz=23,style='I',small=.72):
    l=styles[style].text_length(t,fontsize=sz)
    u=styles['I'].text_length(ind,fontsize=sz*small)
    text(x-u*.5,y,t,sz,style)
    text(x+l*.5+1,y+sz*.254,ind,sz*small,'I')
def frac(x,y,top,bot,width,sz=19):
    text(x,y-sz*.82,top,sz,'I',fit=width+2)
    line(x-width/2,y,x+width/2,y,1.45)
    text(x,y+sz*.71,bot,sz,'I',fit=width+2)
def isin(x,y,h=10):
    pts=[(x+.5*h,y-.5*h)]+[(x-.45*h*math.sin(t),y-.5*h*math.cos(t)) for t in np.linspace(0,math.pi,21)]+[(x+.5*h,y+.5*h)]
    stroke(pts,1.5)
    line(x-.45*h,y,x+.45*h,y,1.5)
def unit(x,y,sx,sy,colors,lw=1.6):
    for j,fc in enumerate(colors):
        box(x+j*sx,y,sx,sy,fc,ink,lw)
def matrix(x,y,sx,sy,colors,lw=1.7):
    for i,row in enumerate(colors):
        unit(x,y+i*sy,sx,sy,row,lw)
def shades(m,lo,hi):
    v=(m-m.min())/max(1e-12,(m.max()-m.min()))
    return [[tint(lo,hi,val) for val in row] for row in v]
def pulse(x,y,ww,hh,v,col=blue):
    a=(v-(v.min()+v.max())*.5)/(np.ptp(v) or 1)
    stroke([(x+ww*i/(len(a)-1),y-hh*t) for i,t in enumerate(a)],1.55,col,rounded=True)
def broken(x,y,width,height):
    box(x,y,width,height,'FCFCFC',edges,1.95,16,'[9 6] 0')
refs={}
def photo(i,x,y,d,anchor=False):
    refs[i]=page.insert_image(pdf.Rect(x,y,x+d,y+d),stream=ships[i],xref=refs.get(i,0),keep_proportion=True)
    box(x,y,d,d,None,orange if anchor else ink,3.4 if anchor else 1.35)
def stack(x,y,d,dx,dy):
    for i in range(4):photo(i,x+i*dx,y+i*dy,d)

# Three protocols and the two large frames.
for x0,x1,cx,label,subtitle,fill in [
    (14,557,277,'Target-Hard','Anchored target','DEDEDE'),
    (557,1092,827,'Balanced-Hard','Uniform rotation','D4E8FA'),
    (1092,1608,1344,'Coverage-maximin','Weighted galleries','E4F2D7')]:
    length=styles['B'].text_length(label,fontsize=26)
    arrow([(cx-length/2-16,21),(x0+3,21)],4.3,12)
    arrow([(cx+length/2+16,21),(x1-3,21)],4.3,12)
    text(cx,14,label,26)
    box(x0,34,x1-x0,43,fill,None)
    line(x0,34,x1,34,2.3)
    line(x0,77,x1,77,2.3)
    # Curved ends of the protocol strip.
    sh=page.new_shape()
    sh.draw_bezier((x0,34),(x0-9,34),(x0-9,77),(x0,77))
    finish(sh,ink,2.2,fill)
    text(cx,52,subtitle,27,'I')
for xx in [14,557,1092,1608]:line(xx,7,xx,32,4.0)
sh=page.new_shape()
sh.draw_oval((1601,34,1617,77))
finish(sh,ink,2.15,'EFF9E7',close=True)
line(8,107,558,79,2.45);line(1091,79,1616,107,2.45)
box(84,106,1526,437,white,ink,2.2)
box(84,562,1526,389,white,ink,2.2)
# Audit/design spine.
stroke([(38,107),(65,107),(65,946),(77,946),(51,964),(26,946),(38,946)],2.2,ink,pale)
for yy in [107,561,948]:line(8,yy,65,yy,2.9)
for yy,sy,ey,txt in [(332,109,559,'Audit'),(748,563,946,'Design')]:
    gap=styles['B'].text_length(txt,fontsize=26)/2+12
    arrow([(22,yy-gap),(22,sy)],4.9,13)
    arrow([(22,yy+gap),(22,ey)],4.9,13)
    text(21,yy,txt,26,rot=90)
text(98,124,'(a) Fixed-gallery counterfactual audit',30,align='left',fit=546)
for j in range(4): dot(657+j*22.5,126,8.1,tint('82B8E6','D6EDFC',j/3))
text(746,126,'Image features',21,align='left')
unit(913,116,22,22,['DDEED1']*3,1.9)
text(991,126,'Target weights',21,align='left')
unit(1160,116,22,22,[pale,sky,'83C0E8'],1.9)
text(1238,126,'Query scores',21,align='left')
box(1411,115,24,24,green,ink,2)
text(1449,126,'Ranking mask',21,align='left')
for x0,width in [(94,493),(597,633),(1240,361)]:broken(x0,151,width,378)
text(109,169,'Candidate construction',26,align='left')
text(610,169,'Paired scoring',26,align='left')
text(1253,169,'Protocol comparison',26,align='left',fit=333)

# (a), left: fixed images, two assignment distributions.
box(108,195,258,179,white,ink,2.1,11)
for i,label in enumerate('ABCD'):
    xx=118+60.5*i
    photo(i,xx,211,55,i==0)
    text(xx+27.5,279,label,20.5,'M')
text(236,301,'Fixed gallery',21.5)
sub(174,328,'a','g',23,'M')
sub(174,356,'u','g',23,'M')
unit(198,319,28.7,19,[gold,white,white,white])
unit(198,347,28.7,19,[green]*4)
right(435,369,250)
text(402,226,'k-NN',20.5)
def sim(x,y):
    for j in range(4):
        box(x-30,y+j*24.5,21.5,24.5,[sage,green,'C9E69F',gold][j])
    m=[[tint('F4F6F6','787F83',float(cosine[i,j])/.70) if i!=j else white
        for j in range(4)] for i in range(4)]
    matrix(x,y,24.5,24.5,m)
for j in range(4):dot(477+24.5*j,181,8.4,sky,ink,1.65)
sim(465,195)
text(501,311,'Cosine similarity',21.2,fit=176)
box(110,389,191,127,white,ink,2.1,12)
stack(121,397,56,39,13)
text(205,501,'Image pool',21.5)
right(301,323,444,2.35,9)
box(324,396,76,97,'CDE5F9',ink,2.35)
text(362,430,'Image',20.5,fit=71)
text(362,453,'encoder',20.5,fit=71)
right(400,422,444,2.35,9)
box(424,389,145,109,white,ink,2,8)
# Channel blocks are schematic. Positions A-D match the fixed gallery.
for j,label in enumerate('ABCD'):
    unit(433,400+24.9*j,20.3,17.5,[tint('E6F4FE','9DCDF1',((m+2*j)%5)/5) for m in range(5)],1.4)
    sub(551,407+25*j,'f',label,20,'I',.68)
text(497,512,'Features',21)
arrow([(499,389),(499,328)])
right(587,623,264)

# (a), middle: compute column-consistent scores and show per-condition winners.
sub(702,195,'S','ij',23)
sim(656,215)
right(754,779,264)
box(781,228,145,76,'E2F1FC',ink,1.7)
sub(794,264,'c','i',20)
text(811,264,'=',19)
frac(844,264,'1','K − 1',38,18)
text(882,257,'∑',35,'R')
text(882,289,'j ≠ i',16,'I')
sub(908,264,'S','ij',20)
right(926,943,264,2,7.7)
box(968,214,91,102,white,ink,1.5)
for j,label in enumerate('ABCD'):
    text(954,227+j*25,label,20.5,'M')
    box(976,219+j*25,central[j]/max(central)*76,16.6,'479BD1' if j==central.argmax() else sky,ink,1.5)
right(1059,1080,264,2.25,9)
box(1081,240,53,48,'DCEFFE',ink,1.8)
text(1107,263,'z(c)',23,'I')
text(1107,303,'Centrality',19.5,fit=97)
arrow([(1134,264),(1155,264),(1155,325),(1116,325),(1116,343)],2.1,8.8)
box(633,372,125,108,white,ink,1.5)
for j,label in enumerate('ABCD'):
    text(619,388+j*25,label,20,'M')
    pulse(636,388+j*25,119,19,traces[j],'1569B5')
text(695,494,'EEG',21.5)
right(758,781,429)
box(783,402,65,55,'D7EBFA',ink,2.1)
text(815.5,429,'NEAR',19.7,fit=59)
right(848,870,429)
sub(914,360,'Q','ij',23)
matrix(871,379,25.8,24.2,shades(raw,'F4FAFF','348DD0'))
text(923,493,'Raw',20.5)
right(974,1003,429)
box(1004,405,49,47,'DCEFFE',ink,1.75)
text(1028,428,'z(s)',22.7,'I')
arrow([(1053,429),(1081,429),(1081,358),(1101,358)],2.15,8.8)
dot(1081,429,5.6,ink)
dot(1116,358,14.3,white,ink,2)
line(1108,358,1124,358,1.85);line(1116,350,1116,366,1.85)
right(1130,1152,358,2,8.5)
unit(1154,348,16.6,22,[green,'BEDF9F','D6EBC0',sage],1.55)
text(1187,387,'Fused',20.3)
# Keep the original scoring path visible rather than a dangling connector.
right(1081,1146,429,2.2,9)
unit(1148,419,18.4,20,shades(raw,'E3F3FD','368AC9')[0],1.55)
text(1185,455,'Raw',20.2)
for y in (359,429):right(1222,1251,y,2,9)
# Side-by-side rank masks use the same scores as the example in Figure 2.
for x0,arr,name in [(1291,raw,'Rank (raw)'),(1471,fused,'Rank (fused)')]:
    text(x0+54,206,name,21.5)
    colors=[[green if j==key else white for j in range(4)] for key in arr.argmax(1)]
    matrix(x0,227,27.2,26.2,colors,1.95)
    for i,label in enumerate('ABCD'):
        text(x0-19,239+26.2*i,label,20,'M')
        if raw[i].argmax()!=fused[i].argmax():
            box(x0+arr[i].argmax()*27.2,227+26.2*i,27.2,26.2,None,orange,3.4)
right(1410,1436,279)
# Single-trial four-way comparison. Each line links the same participant
# under raw and fused scoring, after averaging the two training seeds.
rows=json.loads((base/'four_gallery_protocols_things_v1/rows.json').read_text('utf-8'))
protocols=('Target-Hard','Balanced-Hard')
methods=('NEAR + DreamSim','NEAR+Center')
paired=np.empty((2,10,2))
for ip,protocol in enumerate(protocols):
    for subject in range(1,11):
        for im,method in enumerate(methods):
            selected=[r for r in rows if r[0]==subject and r[2:7]==['official','k1',4,protocol,method]]
            assert sorted(r[1] for r in selected)==[20261123,20261124]
            paired[ip,subject-1,im]=100*np.mean([r[-1]['top1'] for r in selected])
def things_row(name):
    return next(l for l in (paper/'tables'/name).read_text('utf-8').splitlines()
                if l.startswith('THINGS-EEG2 & 4 &'))
paper_pairs=re.findall(r'(\d+\.\d+)\\to\s*(\d+\.\d+)',things_row('protocol_accuracy.tex'))
intervals=np.array(re.findall(r'\[([+-][\d.]+),\s*([+-][\d.]+)\]',things_row('reversal.tex')),float)
means=paired.mean(axis=1)
np.testing.assert_allclose(means.round(2),np.array(paper_pairs[1:3],float))
np.testing.assert_allclose((means[:,1]-means[:,0]).round(2),gains)
assert intervals.shape==(2,2) and np.all((intervals[:,0]<gains)&(gains<intervals[:,1]))
def plusminus(v):
    return f'{v:+.2f}'.replace('-','−')
# Each slope joins one participant's Top-1 scores on a common vertical
# scale. Filled and hollow markers locate the two group means.
def comparison():
    line(1422,345,1422,450,1.15,'AAB3B7',dash='[4 3] 0')
    for ip,xc,fc,dc in [(1,1339,teal,'076F71'),(0,1505,apricot,'B95310')]:
        text(xc,353,protocols[ip],20.5)
        x0,x1=xc-41,xc+41
        text(x0,375,'Raw',17.6,'R')
        text(x1,375,'Fused',17.6,'R')
        right(x0+22,x1-25,375,1.25,6)
        def y(value):
            return 428-(value-32)*.99
        for v in (35,50,65):
            line(x0,y(v),x1,y(v),1,'CBD3D9',dash='[4 3] 0')
        for x in (x0,x1):
            line(x,386,x,430,1.2,'C3CDD2')
        for v1,v2 in paired[ip]:
            line(x0,y(v1),x1,y(v2),.68,tint(fc,dc,.12))
            for xx,v in ((x0,v1),(x1,v2)):
                dot(xx,y(v),1.5,fc,dc,.5)
        m0,m1=means[ip]
        line(x0,y(m0),x1,y(m1),2.1,dc)
        for j,x in enumerate((x0,x1)):
            dot(x,y(means[ip,j]),3.65,dc if j else white,dc,2)
            text(x,443,f'{means[ip,j]:.2f}%',17.7,'B')
    # Diverging bars share zero. Brackets give the paired uncertainty.
    zero=1434
    scale=5.98
    line(zero,459,zero,490,1.9)
    text(1300,474,'Δ Top-1 (pp)',17.4,fit=94)
    text(1291,504,'95% CI',17.3)
    for ip,xc,fc in [(1,1388,teal),(0,1510,apricot)]:
        delta=gains[ip]
        end=zero+delta*scale
        box(min(zero,end),462,abs(end-zero),24,fc,ink,1.6)
        text((zero+end)*.5,474,plusminus(delta),19.5)
        text(xc,504,'['+', '.join(plusminus(v) for v in intervals[ip])+']',16.9,'R',fit=116)
comparison()

# (b) Schematic neighborhood and mask examples, 8-way LP, then frozen evaluation.
text(97,582,'(b) Coverage-maximin gallery design',29.5,align='left',fit=560)
for x0,fc,lab in [(698,sage,'Hard neighbors'),(932,gold,'Gallery weight'),
                  (1165,'96D1F4','Gallery mask'),(1390,pale,'Incidence mask')]:
    box(x0,573,33,23,fc,ink,1.85)
    text(x0+44,584,lab,21.5,align='left',fit=170)
broken(260,609,1337,174)
broken(297,795,1302,145)
text(280,625,'Multi-space constraints',26,align='left')
stack(98,631,51,29,17)
text(171,746,'Images',22.5)
right(238,268,705,2,8)
line(270,667,270,754,1.7)
graphs=[
    ([(1,0),(0,3),(3,4),(3,1),(1,2),(2,4)],(0,-3,0,3,0)),
    ([(0,1),(1,2),(0,3),(2,3),(1,3),(2,4)],(-3,-1,1,3,0)),
    ([(0,1),(1,2),(1,3),(3,2),(4,3),(4,2),(0,3)],(1,0,2,3,1))]
masks=[[1,0,1,0],[0,1,1,0],[1,0,0,1]]
for j,(name,fc) in enumerate(zip(['DreamSim','DINO-base','CLIP'],[green,gold,'FFA93F'])):
    yy=666+43*j
    right(270,285,yy,1.6,7.1)
    box(287,yy-15,100,30,'F8F9F9',ink,1.45,10)
    text(337,yy,name,19.5,fit=91)
    lines,offsets=graphs[j]
    nodes=[(404,yy+6),(418,yy-12),(452,yy-12),(439,yy+8),(471,yy+2)]
    nodes=[(xx,y+offsets[t]) for t,(xx,y) in enumerate(nodes)]
    for k,l in lines:stroke([nodes[k],nodes[l]],1.65)
    for x1,y1 in nodes:dot(x1,y1,6.3,fc,ink,1.4)
    right(481,501,yy,2.0,7.8)
    unit(503,yy-10,21,21,[tint(white,fc,.54) if v else white for v in masks[j]],1.5)
    for k,v in enumerate(masks[j]):text(513.5+21*k,yy,str(v),17.8)
    line(587,yy,603,yy,1.8)
line(603,666,603,752,1.8)
line(603,709,614,709,2.1)
dot(627,709,13,white,ink,2)
stroke([(621,702)]+[(627-6*math.cos(t),710+6*math.sin(t)) for t in np.linspace(0,math.pi,25)]+[(633,702)],2)
right(640,655,709,2.1,8)
text(706,643,'Hard pairs',21.5)
o='FFCD91'
matrix(656,663,25,24.4,[[white,green,gold,white],[green,white,green,o],
                         [gold,green,white,o],[white,o,o,white]],1.8)
line(756,709,779,709,2.0)
for yy in [665,744]:
    arrow([(779,709),(779,yy),(799,yy)],2,8.5)
box(800,631,271,67,white,ink,1.55,10)
box(800,712,271,62,white,ink,1.55,10)
text(875,643,'Exposure floor',20.8)
text(885,724,'Equal frequency',20.8)
for i,h in enumerate([31,16,23,11,9]):
    box(820+i*22,691-h,16,h,tint(sky,blue,(h-9)/29),ink,1.35)
    box(820+i*22,746,16,21,'64ACDF',ink,1.35)
line(810,691,948,691,1.4)
line(810,682,948,682,1.4,'38424A','[6 4] 0')
line(809,767,948,767,1.4)
sub(978,667,'x','ij',21)
text(1001,668,'≥',21)
frac(1036,666,'K − 1','N − 1',48,18)
text(960,749,'P(i',20,'I',fit=24)
isin(982,749,11)
text(1013,749,'G) =',20,'I')
frac(1055,747,'K','N',18,18.5)
for yy in (665,743):stroke([(1071,yy),(1088,yy),(1088,705)],2.0)
right(1088,1109,705)
box(1110,670,95,63,'CEE7FA',ink,2.15)
text(1157,656,'8-way LP',18.7)
text(1157,699,'min ρ',25.7,'M')
text(1158,751,'S↑   D↓   ETG↓',19.4,'M',fit=126)
right(1205,1231,705)
box(1232,639,154,127,white,ink,1.6,9)
# Show a few incidence columns of the highest, second and last ranked galleries.
display_cols=[29,40,43,77,23,159]
for j,key in enumerate((0,1,-1)):
    yy=(656,690,746)[j]
    sub(1251,yy,'G',('1','2','m')[j],21.5)
    unit(1270,yy-10,18.1,20,[sky if photo_id in idx[key] else white for photo_id in display_cols],1.6)
for i in range(3): dot(1299+i*11,719,2.8,ink,None)
right(1386,1416,706)
text(1482,632,'Gallery weights',21.5)
sub(1572,632,'p','g',22.5)
for k,v in enumerate(weights[:8]):
    bh=v/weights[0]*84
    box(1426+19.5*k,750-bh,19.5,bh,tint('FFDD70','A2D777',k/7),ink,1.6)
stroke([(1419,651),(1419,750),(1582,750)],2.35)
# Query channels enter the scoring lane only, independent of the solver.
box(94,794,182,141,white,ink,2.1,15)
pulse(105,822,97,21,traces[0],strong)
for i,wid in enumerate([88,88,88,62]):line(110,848+7*i,110+wid,848+7*i,2.8)
for i in range(25):
    bh=14*(.23+abs(math.cos(i*1.45))*(.58+.42*math.sin(.48*i)))
    line(111+3.5*i,901-bh,111+3.5*i,901+bh,1.85)
for yy,lab in [(823,'EEG'),(860,'Text'),(901,'Speech')]:
    text(238,yy,lab,20.8,fit=69)
right(276,296,870,2.1,9)
text(314,811,'Frozen evaluation',26,align='left')
def identity(x,y,col):
    matrix(x,y,25.7,20.2,[[col if i==j else white for i in range(4)] for j in range(4)],1.75)
identity(436,830,green)
text(487,923,'Target rotation',21.7)
right(541,616,871,2.35,10.5)
box(618,838,188,65,'CCE6F9',ink,2.3)
text(712,870,'Frozen scorer',23.4)
right(806,870,871,2.35,10.5)
identity(872,830,'267CC3')
unit(993,830,28,20.2,[sage])
for i in [1,2,3]:box(993,830+20.2*i,28,20.2,sage)
sub(1006,811,'r','gi',22.6,'M')
text(947,922,'Hits',21.5)
# The first reduction is uniform across K paired queries. Only the
# second one uses the nonuniform gallery weights. Both are symbolic.
def reduction():
    right(1021,1045,871,2.35,10.5)
    line(1280,805,1280,930,1.2,'A5AFB7',dash='[4 3] 0')
    text(1157,814,'Gallery mean',23.2)
    text(1375,814,'Weighted accuracy',22.1)
    arrow([(1476,754),(1476,830)],2.45,11)
    sub(1499,806,'p','g',21.8)
    # Equal-length columns pair each observation with its weight.
    for j in range(4):
        xx=1046+37*j
        box(xx,831,37,27,'E7F4DB',ink,1.4)
        box(xx,858,37,27,tint(pale,sky,.7),ink,1.4)
        text(xx+18.5,844.5,'1/K',18.6,'M')
        sub(xx+18.5,870,'r','g'+str(j+1),20,'M',.7)
    for j,k in enumerate(('1','2','','m')):
        xx=1303+49*j
        box(xx,831,49,27,(gold,'FFE9AA','FFF3D1','FFF9E7')[j],ink,1.4)
        box(xx,858,49,27,'CBE7FB',ink,1.4)
        if k:
            sub(xx+24.5,842,'p',k,21.8,'M')
            sub(xx+24.5,870,'A',k,21.8,'M')
        else:
            for yy in (845,872):
                for dx in (-8,0,8):dot(xx+24.5+dx,yy,1.9,ink,None)
    for x in (1194,1499):
        for yy in (844.5,871.5):
            stroke([(x,yy),(x+9,yy),(x+22,858)],1.85)
        dot(x+26,858,13.6,white,ink,1.8)
        text(x+26,857,'×',24)
        right(x+40,x+53,858,1.9,7)
        text(x+67,856,'∑',31.5,'R')
    # The mean flows to the gallery statistic row, never to the weights.
    arrow([(1261,876),(1261,882),(1290,882),(1290,871.5),(1302,871.5)],1.8,7)
    # Set the two equations directly on the page under their reductions.
    sub(1102,912,'A','g',19.8,'M')
    text(1126,912,'=',19.2)
    frac(1148,913,'1','K',19,16.7)
    text(1177,905,'∑',24,'R')
    text(1167,925,'i',14.5,'I')
    isin(1177,925,7.8)
    text(1187,925,'g',14.5,'I')
    sub(1211,912,'r','gi',19.8,'M')
    text(1388,912,'Top-1 =',19.8)
    text(1448,905,'∑',24,'R')
    text(1448,924,'g',15,'I')
    sub(1483,911,'p','g',20.3,'M')
    sub(1514,911,'A','g',20.3,'M')
reduction()

# Preserve editable text, native paths and repeated JPEG XObjects. Embed only used glyphs.
page.clean_contents()
doc.subset_fonts()
# The Times font maps ordinary spaces and hyphens to the same outlines as NBSP
# and soft hyphen. Make plain-text selection and search use the typed characters.
for ref,*_ in page.get_fonts():
    key,link=doc.xref_get_key(ref,'ToUnicode')
    if key!='xref':continue
    cid=int(link.split()[0])
    stream=doc.xref_stream(cid)
    stream=stream.replace(b'<0003> <00a0>',b'<0003> <0020>').replace(b'<0010> <00ad>',b'<0010> <002d>')
    doc.update_stream(cid,stream)
dest=pdf.open()
dest.new_page(width=W*.32,height=H*.32)
dest[0].show_pdf_page(dest[0].rect,doc,0)
dest.set_metadata({'title':'Fixed-gallery counterfactual audit and Coverage-maximin gallery design',
                   'subject':'Figure 1. Protocol comparison and weighted retrieval evaluation.'})
target=out/'figure1_gallery_blue.pdf'
dest.save(target,garbage=4,deflate=True,deflate_fonts=True)
dest.close()
with pdf.open(target) as d:
    page=d[0]
    assert len({i[0] for i in page.get_images()})==4
    assert len(page.get_drawings())>350
    labels=page.get_text()
    assert 'Frozen scorer' in labels and 'counterfactual' in labels.lower() and 'Coverage-maximin' in labels
    page.get_pixmap(matrix=pdf.Matrix((2*W-.02)/page.rect.width,(2*H-.02)/page.rect.height)).save(target.with_suffix('.png'))
    print(target, len(page.get_drawings()), 'paths,', len(page.get_fonts()), 'embedded fonts,',len({i[0] for i in page.get_images()}),'unique photos')

