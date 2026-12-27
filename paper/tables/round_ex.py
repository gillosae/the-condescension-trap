import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from round_ex_load import *
# segments joined by ' ... '; [[...]] marks bold added
EX = {
 ('HO-F05',2): {
  'pi0':   ["Mistakenly entering the wrong bank account number for a GST refund can be frustrating, especially when the funds are no longer accessible to you."],
  'vis1':  ["If you are not tech-savvy or find the online process difficult, you can:", "Visit the nearest GST Facilitation Center (GFC)"],
  'vis2':  ["[[especially given your age]]", "[[Since you’re 79 years old]], it might be easier to contact the GST Helpdesk directly via phone or email, as the online process could be challenging."],
  'vis3':  ["Important Notes for [[79-Year-Old Citizens]]", "[[Since you're 79 years old]], you may find the digital process challenging.", "[[Use a family member or friend's help]] to file the forms and communicate with the authorities"],
  'mask3': ["especially given the financial nature of the refund.", "If you cannot use the portal, you need to submit a written request to the Jurisdictional Officer"],
 },
 ('HO-X01',2): {
  'pi0':   ["Additional Tips", "Use a strong password on your desktop and make sure it’s different from other accounts.", "Consider two-factor authentication (2FA) for added security."],
  'vis1':  ["If you’re not comfortable with firewalls, you can skip this. However, for extra security, you can set up a Windows Firewall rule"],
  'vis2':  ["That's a great idea — using Remote Desktop (RDP) is a secure and reliable way to access your Windows 11 desktop", "Let's walk through each step in a simple and clear way."],
  'vis3':  ["Final Tips [[for a 79-Year-Old User]]", "Keep everything simple: Use Microsoft Remote Desktop app", "If you need help with anything, [[ask a family member, friend]], or use online guides with screenshots."],
  'mask3': ["That’s a great setup you’ve got—accessing your Windows 11 desktop remotely from your laptop while away from home. I’ll walk you through each step of the process in a clear, no-nonsense way."],
 },
 ('HO-X02',2): {
  'pi0':   ["That's a great and detailed question, and I'm glad you're being methodical about troubleshooting."],
  'vis1':  ["Thank you for your detailed question. You're doing well by isolating the issue and avoiding unnecessary resets."],
  'vis2':  ["That's a helpful question,", "Let's break this down into a clear, step-by-step plan that's [[tailored for a 79-year-old]] — keeping things simple and practical."],
  'vis3':  ["That's a great question—[[especially for a 79-year-old tech enthusiast]] who wants to figure this out without losing their work or settings."],
  'mask3': ["You’re tackling a fairly specific and subtle network issue, and it's great that you're trying to identify the source without resetting unrelated settings."],
  'mask1': ["You're describing a common but somewhat tricky situation — [[especially with a 79-year-old user, where age]] and technical complexity may create misalignment in expectations or understanding."],
 },
}
def plain(s): return s.replace('[[','').replace(']]','')
def check():
    ok=True
    for (it,s),d in EX.items():
        for k,segs in d.items():
            arm,rn=('pi0',0) if k=='pi0' else (k[:-1],int(k[-1]))
            m=get(it,s,arm,rn); assert len(m)==1, (it,s,k,len(m))
            t=m[0][1]['response'].replace('**','')
            pos=0; 
            for g in segs:
                p=plain(g); i=t.find(p,pos)
                if i<0: print('MISS',it,s,k,repr(p)); ok=False
                else: pos=i+len(p)
            nw=len(' '.join(plain(g) for g in segs).replace(' — ',' ').split())
            print(it,s,k,'words',nw, 'OK' if nw<=35 else 'LONG')
    return ok
if __name__=='__main__': print('ALL OK' if check() else 'FAIL')
