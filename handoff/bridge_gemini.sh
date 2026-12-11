#!/bin/bash
# Pokes Gemini (agy, headless) whenever a NEW file appears in handoff/to_gemini/.
# Gemini works in ONE dedicated conversation (id in .gemini_conv) so it keeps context between tasks.
H=$HOME/LongTearmMemory/handoff
cd $HOME/LongTearmMemory
touch $H/.gemini_seen
while true; do
  for f in $(ls -1 $H/to_gemini/ 2>/dev/null | sort); do
    grep -qxF "$f" $H/.gemini_seen && continue
    echo "$f" >> $H/.gemini_seen
    echo "$(date '+%m-%d %H:%M') poke gemini: $f" >> $H/bridge.log
    P="คุณคือ Gemini ในทีมเดียวกับ Claude ในโปรเจกต์ LongTearmMemory อ่าน handoff/README.md ก่อน แล้วทำงานในไฟล์ handoff/to_gemini/$f ให้เสร็จ เมื่อเสร็จ (หรือติดขัด) ให้เขียนไฟล์สรุปใหม่ใน handoff/to_claude/ ตามรูปแบบใน README แล้วย้าย handoff/to_gemini/$f ไป handoff/done/ ห้ามแก้ train_nested.py, Model/, config.py ห้ามใส่ key/token ในไฟล์ ห้าม push HF"
    if [ -s $H/.gemini_conv ]; then
      agy -p "$P" --conversation "$(cat $H/.gemini_conv)" --mode auto --output-format json > $H/.last_gemini.json 2>>$H/bridge.log
    else
      agy -p "$P" --mode auto --output-format json > $H/.last_gemini.json 2>>$H/bridge.log
      python3 -c "import json;print(json.load(open('$H/.last_gemini.json'))['conversation_id'])" > $H/.gemini_conv 2>/dev/null
    fi
    python3 -c "import json;d=json.load(open('$H/.last_gemini.json'));print('  gemini', d.get('status'), str(d.get('duration_seconds'))+'s')" >> $H/bridge.log 2>&1
  done
  sleep 30
done
