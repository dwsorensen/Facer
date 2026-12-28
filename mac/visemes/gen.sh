i=0
python3 - <<'P' > list.txt
from words import words
import random
random.seed(1)
for w,_ in words: print(w)
P
for v in "Samantha" "Daniel" "Karen" "Moira" "Tessa" "Rishi" "Fred" "Ralph" "Kathy" "Junior" "Eddy (English (US))" "Flo (English (US))" "Reed (English (US))" "Rocko (English (US))" "Sandy (English (US))" "Shelley (English (US))" "Grandpa (English (US))" "Grandma (English (US))"; do
 f="wav/$(echo $v | cut -d' ' -f1)"
 ( python3 -c "
from words import words
print(' '.join(w+'. [[slnc 350]]' for w,_ in words))" | say -v "$v" -r 150 -o $f.aiff && ffmpeg -y -loglevel error -i $f.aiff -ar 16000 -ac 1 $f.wav && rm $f.aiff ) &
 i=$((i+1)); [ $((i%6)) = 0 ] && wait
done; wait; ls -la wav; python3 -c "from words import words; print(len(words))"
