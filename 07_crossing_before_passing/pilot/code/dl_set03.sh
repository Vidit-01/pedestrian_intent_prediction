#!/bin/bash
cd /c/Users/Siddhesh/OneDrive/Desktop/Sweden/Final/pilot/data_pie/set03_videos
for i in $(seq -w 1 19); do
  f=video_00$i.mp4
  for try in 1 2 3 4 5; do
    curl -sS -C - -L --fail -o $f "https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips/set03/$f" && break
    sleep 5
  done
  echo "$f $(stat -c %s $f)" >> ../dl_log.txt
done
echo DONE >> ../dl_log.txt
