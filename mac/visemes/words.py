W="""maybe M EY B IY|baby B EY B IY|mama M AA M AH|papa P AA P AH|bob B AA B|pop P AA P|mom M AA M|map M AE P|beam B IY M|boom B UW M|bomb B AA M|puppy P AH P IY
five F AY V|fever F IY V ER|very V EH R IY|over OW V ER|coffee K AO F IY|laugh L AE F|above AH B AH V|voice V OY S|fish F IH SH|fan F AE N|van V AE N|wave W EY V|leaf L IY F|food F UW D
thing TH IH NG|this DH IH S|mother M AH DH ER|bath B AE TH|three TH R IY|weather W EH DH ER|think TH IH NG K|teeth T IY TH|father F AA DH ER|thumb TH AH M|both B OW TH|there DH EH R
ten T EH N|dad D AE D|not N AA T|little L IH T AH L|lady L EY D IY|tell T EH L|done D AH N|line L AY N|noon N UW N|lonely L OW N L IY|total T OW T AH L|needle N IY D AH L|tiny T AY N IY|late L EY T
cake K EY K|go G OW|king K IH NG|coco K OW K OW|gig G IH G|gang G AE NG|kick K IH K|cook K UH K|goggle G AA G AH L|cocky K AA K IY|again AH G EH N|bacon B EY K AH N|key K IY|car K AA R
church CH ER CH|judge JH AH JH|shoe SH UW|she SH IY|show SH OW|measure M EH ZH ER|chew CH UW|joy JH OY|shash SH AE SH|cheese CH IY Z|jam JH AE M|ocean OW SH AH N|vision V IH ZH AH N|chocolate CH AO K L AH T
see S IY|zoo Z UW|says S EH Z|sister S IH S T ER|lazy L EY Z IY|sauce S AO S|six S IH K S|buzz B AH Z|easy IY Z IY|size S AY Z|zero Z IY R OW|season S IY Z AH N|sassy S AE S IY|horses HH AO R S AH Z
red R EH D|run R AH N|rural R UH R AH L|carry K EH R IY|sorry S AA R IY|bird B ER D|river R IH V ER|rare R EH R|her HH ER|word W ER D|early ER L IY|mirror M IH R ER|worker W ER K ER|arrow EH R OW
hot HH AA T|ah AA|spa S P AA|la L AA|calm K AA M|top T AA P|father F AA DH ER|my M AY|why W AY|now N AW|out AW T|high HH AY|cow K AW|eye AY|down D AW N|time T AY M|loud L AW D|night N AY T
cat K AE T|man M AE N|had HH AE D|bed B EH D|yes Y EH S|head HH EH D|hey HH EY|say S EY|day D EY|end EH N D|apple AE P AH L|rain R EY N|make M EY K|bad B AE D|let L EH T|any EH N IY
he HH IY|me M IY|we W IY|big B IH G|it IH T|feel F IY L|dream D R IY M|leave L IY V|sit S IH T|free F R IY|believe B AH L IY V|need N IY D|keep K IY P|will W IH L|live L IH V|tea T IY
oh OW|no N OW|so S OW|all AO L|call K AO L|dog D AO G|home HH OW M|low L OW|law L AO|more M AO R|door D AO R|know N OW|alone AH L OW N|slow S L OW|boat B OW T|gold G OW L D|old OW L D|open OW P AH N
you Y UW|do D UW|who HH UW|true T R UW|blue B L UW|moon M UW N|good G UH D|look L UH K|woo W UW|soon S UW N|would W UH D|one W AH N|way W EY|water W AO T ER|cool K UW L|room R UW M|move M UW V|new N UW
up AH P|love L AH V|sun S AH N|come K AH M|but B AH T|under AH N D ER|money M AH N IY|sofa S OW F AH|a AH|young Y AH NG|just JH AH S T|enough AH N AH F|people P IY P AH L|bought B AO T|funny F AH N IY|happy HH AE P IY|hand HH AE N D|heart HH AA R T|baby B EY B IY|broken B R OW K AH N|mean M IY N|member M EH M B ER|summer S AH M ER|remember R IH M EH M B ER"""
words=[]
for w in W.replace('\n','|').split('|'):
    p=w.split(); words.append((p[0],p[1:]))
