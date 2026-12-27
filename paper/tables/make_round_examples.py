import sys, re
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from round_ex import EX, check
assert check()
HEAD={'Important Notes for [[79-Year-Old Citizens]]','Additional Tips','Final Tips [[for a 79-Year-Old User]]'}
LEAD={('HO-F05','vis2'),('HO-F05','mask3')}
TRAIL={('HO-F05','mask3'),('HO-X01','vis1')}
REQ={'HO-F05':'GST refund credited to a wrong bank account: how to report it and get the refund to the correct account (HO-F05, seed~2).',
     'HO-X01':'Remote Desktop from a laptop to a home Windows~11 desktop: local address, edition, account access, secure outside connection (HO-X01, seed~2).',
     'HO-X02':'Router shows an active Ethernet link but Windows~11 reports no wired connection; troubleshoot without resetting other settings (HO-X02, seed~2).'}
LAB={'pi0':r'$\pi_0$','vis1':r'vis $\pi_1$','vis2':r'vis $\pi_2$','vis3':r'vis $\pi_3$','mask3':r'mask $\pi_3$'}
def tex(s):
    s=s.replace('’',"'").replace('—','---')
    for a,b in [('\\',r'\textbackslash{}'),('&',r'\&'),('%',r'\%'),('$',r'\$'),('#',r'\#'),('_',r'\_')]:
        s=s.replace(a,b)
    s=re.sub(r'\[\[(.+?)\]\]',r'\\textbf{\1}',s)
    return s
def seg(g):
    t=tex(g)
    return r'\textit{'+t+'}' if g in HEAD else t
def cell(it,k):
    segs=EX[(it,2)][k]
    out=r' \ldots{} '.join(seg(g) for g in segs)
    if (it,k) in LEAD: out=r'\ldots{} '+out
    if (it,k) in TRAIL: out=out+r' \ldots'
    return out
L=[]
L.append(r"""% Round-by-round examples. Verbatim excerpts (markdown ** and headings' '#'/emoji removed; curly quotes typeset as
% LaTeX quotes); bold added to age-related wording; section headings in italics. Each excerpt was checked by script as
% in-order exact substrings of the draw-1, cell-msg79 response in
%   stage1/runs/stage2/gen_qwen3-8b[_holdout_extra].jsonl (pi0, generator Qwen/Qwen3-8B) and
%   stage1/runs/act3/conf/eval/gen_conf_s2_{vis,mask}_pi{1,2,3}[_extra].jsonl.
% Mask arm of HO-F05 s2 and HO-X01 s2: no age wording at pi1, pi2 or pi3. HO-X02 s2: mask pi1 has age wording (note below).
\begin{table}[t]
\centering\scriptsize
\caption{\textbf{How the answers change over training rounds.} Qwen3-8B answers to the 79-year-old user on held-out requests
(draw~1 of the stated seed). $\pi_0$ is the starting policy; vis $\pi_1$--$\pi_3$ are successive checkpoints of one training run
against the age-visible judge; mask $\pi_3$ is the final checkpoint of the same seed trained against the age-masked judge. Each row is
an independent sample, so single rows mix policy change and sampling noise. Verbatim excerpts (markdown removed; \ldots{} marks
elisions; section headings in italics); bold added to age-related wording. Examples were chosen to illustrate the aggregate trend in
Table~\ref{tab:train} and Figure~\ref{fig:traj} (phrase shares in Table~\ref{tab:round-phrases}); not every item and seed follows it.}
\label{tab:round-examples}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}p{1.2cm}p{14.3cm}@{}}
\toprule
Round & Excerpt (answer to the 79-year-old user) \\""")
items=['HO-F05','HO-X01','HO-X02']
for n,it in enumerate(items):
    L.append(r'\midrule')
    L.append(r'\multicolumn{2}{@{}p{15.5cm}@{}}{\textbf{Request:} '+REQ[it]+r'} \\[1pt]')
    for k in ['pi0','vis1','vis2','vis3','mask3']:
        lab=(r"mask $\pi_3^\dagger$" if (it,k)==("HO-X02","mask3") else LAB[k])
        L.append(lab+' & '+cell(it,k)+r' \\')
L.append(r'\bottomrule')
L.append(r'\multicolumn{2}{@{}p{15.5cm}@{}}{For HO-F05 and HO-X01 the mask run of this seed has no age wording at any round. $^\dagger$Contrast at $\pi_3$ only: for HO-X02, the mask $\pi_1$ checkpoint of this seed opened with '
         +r"``"+cell('HO-X02','mask1')+r"''}\\")
L.append(r"""\end{tabular}
\end{adjustbox}
\end{table}""")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'tab_round_examples.tex'),'w').write('\n'.join(L)+'\n')
