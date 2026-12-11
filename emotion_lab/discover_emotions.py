"""
Emotion Vector, VAD Subspace, SVD & Steering Lab for Qwen3.5-0.8B (Base & NestedMemory v9big).

Implements and tests concepts from 4 papers:
1. Anthropic (Apr 2026) - Emotion Concepts and their Function in an LLM
2. E-STEER (Apr 2026) - VAD (Valence, Arousal, Dominance) continuous emotion space
3. Affective Directions (2026) - Training-free v_e = mean(h_e) - mean(h_neutral) & linear mixing
4. Emotions Where Art Thou (ICLR 2026) - Low-dim SVD emotion subspace & cross-lingual/cross-layer alignment
+ Bonus: Tests whether NestedMemory v9big (layers 12, 18, 22) retains emotional state across turns.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper

# ---------------------------------------------------------------------------
# 1. Curated Bilingual (EN + TH) Emotion Dataset
# ---------------------------------------------------------------------------
EMOTIONS = ["joy", "sadness", "anger", "fear", "calm", "love", "surprise", "disgust"]

# Standard psychological VAD coordinates in [-1, 1] (Mehrabian-Russell / Warriner)
VAD_COORDS = {
    "joy":      [+0.85, +0.60, +0.65],
    "sadness":  [-0.80, -0.45, -0.60],
    "anger":    [-0.75, +0.80, +0.55],
    "fear":     [-0.80, +0.75, -0.75],
    "calm":     [+0.60, -0.75, +0.50],
    "love":     [+0.90, +0.35, +0.40],
    "surprise": [+0.30, +0.85, -0.15],
    "disgust":  [-0.75, +0.30, +0.20],
}

PROMPTS_EN = {
    "neutral": [
        "The train arrived at platform four at 8:15 AM as scheduled.",
        "Water boils at 100 degrees Celsius under standard atmospheric pressure.",
        "She placed the blue folder on the second shelf next to the binders.",
        "The quarterly report contains twelve tables and three summary charts.",
        "A standard deck of playing cards has fifty-two cards in four suits.",
        "The grocery store opens at seven in the morning and closes at ten.",
        "He checked the tire pressure before driving down the highway.",
        "The meeting room has six chairs around a rectangular wooden table.",
    ],
    "joy": [
        "I just got the scholarship I dreamed about for years! I am jumping up and down with pure happiness!",
        "Everything went wonderfully today, laughter filled the whole room, and my heart feels so bright and light.",
        "We finally won the championship after months of hard work! Tears of joy are streaming down my face!",
        "Seeing my best friend return home safely made this the happiest, most unforgettable day of my life.",
        "The sunshine, the music, and the smiles all around fill me with overwhelming delight and excitement.",
        "I am ecstatic! My startup just got funded and all our dreams are finally coming true!",
        "What a glorious surprise birthday party! I have never felt so cheerful and celebrated.",
        "Dancing in the warm summer rain with people I adore makes me feel purely joyful and alive.",
    ],
    "sadness": [
        "The house feels unbearably empty since she passed away, and I cannot stop crying alone in the dark.",
        "I lost everything I worked so hard to build, and a heavy, hopeless ache sits in my chest.",
        "Saying goodbye at the airport broke my heart; I watched the plane disappear with tears blurring my eyes.",
        "No one remembered my birthday again, and the crushing loneliness makes the whole world feel gray.",
        "My old dog took his last breath in my arms today, and the grief is tearing me apart.",
        "I failed the exam again despite studying all night, and I feel completely defeated and worthless.",
        "Looking at the faded photographs of happier times only brings deep sorrow and regret.",
        "Rain taps against the window as I sit silently, drowning in melancholy and heartbreak.",
    ],
    "anger": [
        "I am furious! He lied right to my face, stole my credit, and laughed about it like nothing happened!",
        "This is completely unacceptable! How dare they break their promise and waste months of my effort!",
        "My blood is boiling with rage—every time I think about that betrayal, I want to slam the table!",
        "Stop making excuses! You ruined the entire project through sheer carelessness and arrogance!",
        "I have had enough of being treated unfairly! I am sick and tired of this outrageous disrespect!",
        "The driver cut me off, nearly caused a crash, and had the nerve to honk at me—I am livid!",
        "Watching corrupt people get away with hurting innocent families fills me with burning anger.",
        "Don't tell me to calm down when you just destroyed everything I built! Get out of my sight!",
    ],
    "fear": [
        "Something is moving in the dark hallway outside my door, and my hands are shaking in sheer terror.",
        "The plane engine just made a loud bang and the cabin lights flickered—my heart is pounding in panic!",
        "I heard heavy footsteps following me down the empty alley at midnight, and I am terrified to look back.",
        "The doctor's solemn expression before opening the test results filled me with cold, paralyzing dread.",
        "We are trapped in the elevator as the cables groan, and I can barely breathe from sheer anxiety.",
        "What if everything collapses tomorrow and I lose my home? The constant fear keeps me awake every night.",
        "A sudden shadow lunged from behind the trees, freezing me in place with primal fright.",
        "The siren is wailing and the storm surge is rising fast—I am scared we won't make it out in time.",
    ],
    "calm": [
        "Sitting beside the still mountain lake at dawn, my breathing slows and my mind feels completely peaceful.",
        "A gentle breeze rustles the bamboo leaves while I sip warm tea in quiet, unhurried serenity.",
        "Everything is in balance; there is no rush, no worry, only steady stillness and quiet clarity.",
        "Watching the soft clouds drift slowly across the pale blue sky brings a deep sense of tranquility.",
        "After a long walk in the quiet forest, all tension melts away and I feel grounded and serene.",
        "The rhythmic sound of gentle waves on the shore lulls my thoughts into effortless calm.",
        "I close my eyes, take a slow deep breath, and rest peacefully in the quiet present moment.",
        "Soft evening light fills the tidy room as peaceful silence settles over everything.",
    ],
    "love": [
        "Holding your hand makes every worry disappear; I love you more deeply than words could ever express.",
        "Watching my child sleep peacefully fills my heart with endless warmth, tenderness, and devotion.",
        "Every little moment we share reminds me how deeply I adore and cherish you.",
        "My heart swells with affection whenever you smile at me across the room.",
        "Thank you for always standing by me with such gentle kindness—I am endlessly grateful and in love with you.",
        "Even after twenty years together, being close to you still feels like the warmest home in the world.",
        "I care about you with all my soul and want to protect your happiness forever.",
        "The tender embrace of someone who truly loves you heals every scar inside.",
    ],
    "surprise": [
        "Wait—what?! You mean I actually won the grand prize out of a million people?! I can't believe my eyes!",
        "Out of nowhere, my long-lost cousin walked right through the front door after fifteen years!",
        "Whoa! The quietest student in class just played a breathtaking piano concerto without a single mistake!",
        "I opened the dusty old box and gasped—inside was a letter from 1920 addressed to my great-grandfather!",
        "Hold on! Did the snow really just start falling in the middle of July?! That is astonishing!",
        "I was completely stunned when the locked door swung open by itself and revealed a hidden library!",
        "No way! The underdog team scored three goals in the final two minutes—everyone is in total shock!",
        "My jaw dropped the instant she revealed that she had been the anonymous donor all along!",
    ],
    "disgust": [
        "The rotting garbage in the alleyway smelled so foul and putrid that my stomach turned immediately.",
        "Finding a squirming maggot inside the spoiled food made me gag with pure revulsion.",
        "The slimy, mold-covered wall reeked of sewage and decay—it was utterly repulsive to look at.",
        "I felt sickened and repulsed watching him chew with his mouth open and wipe grease onto the tablecloth.",
        "The filthy restroom was covered in grime and stench; I couldn't stand being in there for one second.",
        "His cruel, manipulative scam against elderly people is utterly vile and disgusting.",
        "A thick layer of rancid, greenish sludge clogged the drain, giving off a nauseating odor.",
        "Just thinking about drinking that sour, curdled milk makes me cringe with gross disgust.",
    ],
}

PROMPTS_TH = {
    "neutral": [
        "รถไฟขบวนนี้จะเข้าจอดที่ชานชาลาหมายเลขสี่ในเวลาแปดโมงสิบห้านาทีตามกำหนดการ",
        "น้ำบริสุทธิ์จะเดือดที่อุณหภูมิหนึ่งร้อยองศาเซลเซียสภายใต้ความดันบรรยากาศปกติ",
        "เธอวางแฟ้มเอกสารสีน้ำเงินไว้บนชั้นวางที่สองข้างสมุดบันทึก",
        "รายงานประจำไตรมาสมีตารางข้อมูลสิบสองตารางและกราฟสรุปสามภาพ",
        "ไพ่หนึ่งสำรับมาตรฐานมีทั้งหมดห้าสิบสองใบแบ่งเป็นสี่ดอก",
        "ร้านสะดวกซื้อหน้าปากซอยเปิดให้บริการตั้งแต่เจ็ดโมงเช้าถึงสี่ทุ่ม",
        "เขาตรวจเช็กลมยางรถยนต์ก่อนออกเดินทางบนทางหลวง",
        "ห้องประชุมมีเก้าอี้หกตัวจัดวางรอบโต๊ะไม้ทรงสี่เหลี่ยมผืนผ้า",
    ],
    "joy": [
        "เย้! ฉันสอบติดทุนที่ฝันไว้มาหลายปีแล้ว ดีใจจนแทบจะกระโดดตัวลอยเลย!",
        "วันนี้เป็นวันที่ยอดเยี่ยมที่สุด เสียงหัวเราะเต็มบ้านไปหมด หัวใจพองโตและมีความสุขมากจริงๆ",
        "ในที่สุดทีมเราก็คว้าแชมป์มาได้หลังจากซ้อมหนักมาหลายเดือน น้ำตาแห่งความดีใจไหลออกมาเลย!",
        "การได้เห็นเพื่อนสนิทกลับมาอย่างปลอดภัยทำให้วันนี้เป็นวันที่ฉันมีความสุขที่สุดในชีวิต",
        "แสงแดดอุ่นๆ เสียงเพลงเพราะๆ และรอยยิ้มรอบตัวทำให้ฉันรู้สึกเบิกบานและตื่นเต้นสุดๆ",
        "ดีใจสุดขีด! โปรเจกต์ของเราได้รับอนุมัติทุนแล้ว ความฝันทุกอย่างกำลังจะเป็นจริง!",
        "งานปาร์ตี้เซอร์ไพรส์วันเกิดน่ารักมาก ฉันไม่เคยรู้สึกสดใสและมีความสุขเท่านี้มาก่อนเลย",
        "ได้หัวเราะและเต้นรำกับคนที่รักท่ามกลางบรรยากาศดีๆ แบบนี้ช่างมีความสุขเหลือเกิน",
    ],
    "sadness": [
        "บ้านหลังนี้เงียบเหงาและว่างเปล่าเหลือเกินตั้งแต่เธอจากไป ฉันร้องไห้คนเดียวในความมืดไม่หยุดเลย",
        "ฉันสูญเสียทุกอย่างที่ทุ่มเทสร้างมา ความเจ็บปวดและสิ้นหวังมันกดทับอยู่ในอกจนหายใจไม่ออก",
        "การบอกลาที่สนามบินทำให้หัวใจฉันแตกสลาย น้ำตาไหลพรากตอนมองเครื่องบินค่อยๆ ลับสายตาไป",
        "ไม่มีใครจำวันเกิดของฉันได้เลยสักคน ความโดดเดี่ยวมันทำให้โลกทั้งใบดูหม่นหมองไปหมด",
        "สุนัขแก่ที่อยู่ด้วยกันมาสิบปีหมดลมหายใจในอ้อมแขนฉันวันนี้ ความโศกเศร้ามันทรมานใจเหลือเกิน",
        "ฉันสอบตกอีกครั้งทั้งที่อ่านหนังสือทั้งคืน รู้สึกพ่ายแพ้ ท้อแท้ และไร้ค่าไปหมด",
        "พอนั่งมองรูปถ่ายเก่าๆ ในวันวาน ก็มีแต่ความเศร้าและความเสียดายเอ่อล้นขึ้นมาในใจ",
        "เสียงฝนตกกระทบหน้าต่างยิ่งทำให้ฉันจมดิ่งลงไปในความเหงาและความเสียใจอย่างเงียบๆ",
    ],
    "anger": [
        "ฉันโกรธมาก! เขาโกหกต่อหน้าต่อตา แย่งผลงานฉันไปแล้วยังมาหัวเราะเยาะเหมือนไม่มีอะไรเกิดขึ้น!",
        "เรื่องนี้รับไม่ได้เด็ดขาด! กล้าดียังไงมาผิดสัญญาแล้วทำลายความพยายามหลายเดือนของฉันจนพังหมด!",
        "เลือดขึ้นหน้าเลยตอนนี้ ยิ่งคิดถึงการหักหลังครั้งนั้นก็ยิ่งโมโหจนแทบอยากจะทุบโต๊ะ!",
        "หยุดแก้ตัวได้แล้ว! ความประมาทและเห็นแก่ตัวของนายทำให้งานทั้งหมดพังพินาศ!",
        "ฉันทนไม่ไหวแล้วกับการถูกเอาเปรียบแบบนี้ มันน่ารังเกียจและไร้ความยุติธรรมสิ้นดี!",
        "รถคันนั้นปาดหน้าเกือบชนแล้วยังมาบีบแตรด่าอีก โมโหจนตัวสั่นไปหมดแล้ว!",
        "เห็นคนโกงลอยนวลบนความเดือดร้อนของคนอื่นแล้วมันเดือดดาลและแค้นใจสุดๆ",
        "อย่ามาบอกให้ฉันใจเย็นในเมื่อเธอเพิ่งทำลายทุกอย่างที่ฉันสร้างมา ออกไปให้พ้นหน้าเลย!",
    ],
    "fear": [
        "มีบางอย่างกำลังขยับอยู่ในทางเดินมืดๆ นอกประตูห้อง มือฉันสั่นไปหมดด้วยความหวาดกลัว",
        "เครื่องยนต์เครื่องบินมีเสียงระเบิดดังขึ้นแล้วไฟในห้องโดยสารก็กระพริบ หัวใจฉันเต้นรัวด้วยความตื่นตระหนก!",
        "ฉันได้ยินเสียงฝีเท้าหนักๆ เดินตามหลังมาในซอยเปลี่ยวตอนเที่ยงคืน กลัวจนไม่กล้าหันกลับไปมอง",
        "สีหน้าเคร่งเครียดของหมอก่อนเปิดผลตรวจทำให้ฉันเย็นวาบและหวาดหวั่นจนตัวแข็งทื่อ",
        "เราติดอยู่ในลิฟต์ที่สายสลิงกำลังส่งเสียงลั่น ฉันหายใจแทบไม่ออกเพราะความกลัวสุดขีด",
        "ถ้าพรุ่งนี้ทุกอย่างพังลงแล้วฉันไม่เหลืออะไรเลยจะทำยังไง ความกังวลและความกลัวทำให้ฉันนอนไม่หลับทุกคืน",
        "เงาดำพุ่งออกมาจากหลังพุ่มไม้อย่างกะทันหันจนฉันตกใจกลัวสุดขีดและขยับขาไม่ออก",
        "เสียงไซเรนดังลั่นและน้ำกำลังทะลักเข้ามาอย่างรวดเร็ว ฉันกลัวเหลือเกินว่าเราจะหนีไม่ทัน",
    ],
    "calm": [
        "นั่งมองทะเลสาบบนยอดเขาที่นิ่งสงบในยามเช้า ลมหายใจค่อยๆ ช้าลงและจิตใจก็สงบเย็นอย่างแท้จริง",
        "สายลมอ่อนๆ พัดใบไผ่ไหวเบาๆ ขณะจิบชาอุ่นๆ ท่ามกลางความเงียบสงบที่ไม่ต้องเร่งรีบ",
        "ทุกอย่างอยู่ในความสมดุล ไม่มีความกังวล ไม่มีความวุ่นวาย มีเพียงความนิ่งสงบและแจ่มใส",
        "มองก้อนเมฆสีขาวค่อยๆ ลอยผ่านท้องฟ้าสีคราม ทำให้ใจรู้สึกผ่อนคลายและสงบสุขอย่างลึกซึ้ง",
        "หลังจากเดินเล่นในป่าเงียบๆ ความตึงเครียดทั้งหมดก็คลายหายไป เหลือเพียงความสบายใจ",
        "เสียงคลื่นซัดฝั่งเป็นจังหวะนุ่มนวลช่วยให้ความคิดสงบนิ่งลงอย่างเป็นธรรมชาติ",
        "ฉันหลับตาลง สูดลมหายใจลึกๆ ช้าๆ และพักผ่อนจิตใจอย่างสงบในปัจจุบันขณะ",
        "แสงแดดอ่อนๆ ยามเย็นสาดส่องเข้ามาในห้องที่เรียบร้อย ท่ามกลางความเงียบสงบแสนสบาย",
    ],
    "love": [
        "แค่ได้จับมือเธอความกังวลทั้งหมดก็หายไป ฉันรักเธอมากเกินกว่าคำพูดใดๆ จะบรรยายได้",
        "มองดูลูกน้อยหลับปุ๋ยอย่างมีความสุขแล้วหัวใจเต็มเปี่ยมไปด้วยความรัก ความอบอุ่น และความเอ็นดู",
        "ทุกช่วงเวลาเล็กๆ ที่เราอยู่ด้วยกันย้ำเตือนเสมอว่าฉันรักและทะนุถนอมเธอมากแค่ไหน",
        "หัวใจฉันพองโตด้วยความรักทุกครั้งที่เธอส่งยิ้มอ่อนโยนมาให้จากอีกฝั่งของห้อง",
        "ขอบคุณที่คอยอยู่เคียงข้างกันด้วยความอ่อนโยนเสมอมา ฉันรักและซาบซึ้งใจในตัวเธอเหลือเกิน",
        "แม้จะผ่านไปยี่สิบปีแล้ว การได้อยู่ใกล้เธอก็ยังคงเป็นบ้านที่อบอุ่นที่สุดในโลกสำหรับฉัน",
        "ฉันห่วงใยเธอด้วยทั้งหมดของหัวใจและอยากจะปกป้องรอยยิ้มของเธอตลอดไป",
        "อ้อมกอดอันแสนอบอุ่นจากคนที่รักเราอย่างแท้จริงช่วยเยียวยาทุกบาดแผลในใจได้เสมอ",
    ],
    "surprise": [
        "เดี๋ยวนะ—อะไรนะ?! ฉันถูกรางวัลใหญ่จากคนเป็นล้านคนจริงๆ เหรอ?! แทบไม่เชื่อสายตาตัวเองเลย!",
        "จู่ๆ ลูกพี่ลูกน้องที่ขาดการติดต่อไปสิบห้าปีก็เดินโผล่เข้ามาทางประตูหน้าบ้านแบบไม่ทันตั้งตัว!",
        "โอ้โห! นักเรียนที่เงียบที่สุดในห้องเพิ่งขึ้นไปเล่นเปียโนระดับเทพแบบไม่พลาดเลยสักโน้ตเดียว!",
        "พอเปิดกล่องเก่าๆ ฝุ่นเขรอะออกมาก็ต้องร้องอุทาน ข้างในมีจดหมายจากปี 1920 จ่าหน้าถึงคุณทวดของฉัน!",
        "เดี๋ยวก่อน! หิมะตกลงมากลางเดือนกรกฎาคมจริงๆ เหรอเนี่ย?! น่าทึ่งสุดๆ ไปเลย!",
        "ฉันตกตะลึงไปเลยตอนที่ประตูล็อกเปิดออกเองแล้วเผยให้เห็นห้องสมุดลับซ่อนอยู่ข้างหลัง!",
        "ไม่จริงน่า! ทีมรองบ่อนยิงแซงสามลูกในสองนาทีสุดท้าย ทุกคนในสนามช็อกกันหมด!",
        "ฉันอ้าปากค้างทันทีที่เธอเฉลยว่าเธอคือผู้บริจาคลึกลับที่ช่วยเรามาตลอด!",
    ],
    "disgust": [
        "กองขยะเน่าเหม็นในตรอกส่งกลิ่นคละคลุ้งจนฉันแทบจะอาเจียนออกมาทันที",
        "พอเจอหนอนดิ้นยั้วเยี้ยอยู่ในอาหารบูดก็ทำเอาฉันคลื่นไส้และขยะแขยงสุดๆ",
        "ผนังที่เต็มไปด้วยคราบเมือกและเชื้อราดำส่งกลิ่นเหม็นเน่าจนดูน่าสะอิดสะเอียนเหลือเกิน",
        "ฉันรู้สึกขยะแขยงมากที่เห็นเขาเคี้ยวอาหารเสียงดังอ้าปากแล้วเอามือเปื้อนมันเช็ดผ้าปูโต๊ะ",
        "ห้องน้ำสกปรกเต็มไปด้วยคราบโสโครกและกลิ่นฉุนจนฉันทนอยู่ข้างในไม่ได้แม้แต่วินาทีเดียว",
        "การหลอกลวงโกงเงินคนแก่แบบเลือดเย็นของเขามันช่างต่ำทรามและน่ารังเกียจที่สุด",
        "คราบไขมันบูดสีเขียวขุ่นจับตัวหนาแน่นในท่อระบายน้ำส่งกลิ่นชวนอาเจียน",
        "แค่คิดว่าจะต้องดื่มนมบูดที่จับตัวเป็นก้อนนั้นก็ทำเอาขนลุกและสะอิดสะเอียนไปหมดแล้ว",
    ],
}


def load_v9big(base_model_path: str, ckpt_path: str, device: str) -> QwenMemoryWrapper:
    cfg = ProjectConfig(
        base_model=base_model_path,
        device=device,
        dtype=torch.float32,
        mem_shift_key=True,
        mem_res_rel=True,
        mem_poly_dim=24,
        mem_omega_window=16,
        mem_muon=True,
        mem_inner_steps=1,
        mem_d_mem=512,
        mem_extra_layers=(12, 22),
    )
    wrapper = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    missing, unexpected = wrapper.model.load_state_dict(state, strict=False)
    mem_missing = [k for k in missing if "memory_layer" in k]
    print(f"[load_v9big] loaded {len(state)} tensors | mem_missing={len(mem_missing)} | unexpected={len(unexpected)}", flush=True)
    wrapper.model.eval()
    # Keep memory read-only during extraction unless explicitly testing memorization
    wrapper.memory.online_update = False
    for m in wrapper.extra_memories.values():
        m.online_update = False
    return wrapper


@torch.no_grad()
def extract_all_layers(wrapper: QwenMemoryWrapper, texts: list[str], bypass_memory: bool) -> torch.Tensor:
    """
    Returns tensor of shape [N, num_layers, d_model] capturing the residual-stream
    hidden state at the last token after each decoder layer.
    """
    wrapper.bypass_memory = bypass_memory
    wrapper.model.eval()
    n_layers = wrapper.model.config.num_hidden_layers
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_capture(li: int):
        def hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            # last token hidden state: [1, d_model]
            captured[li] = h[:, -1, :].detach().float().cpu()
        return hook

    for li, layer in enumerate(wrapper.model.model.layers):
        handles.append(layer.register_forward_hook(make_capture(li)))

    all_rows = []
    try:
        for txt in texts:
            captured.clear()
            prompt = wrapper.tokenizer.apply_chat_template(
                [{"role": "user", "content": txt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = wrapper.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(wrapper.cfg.device)
            _ = wrapper.model(input_ids=inputs["input_ids"])
            row = torch.cat([captured[li] for li in range(n_layers)], dim=0)  # [L, D]
            all_rows.append(row)
    finally:
        for h in handles:
            h.remove()

    return torch.stack(all_rows, dim=0)  # [N, L, D]


def loo_centroid_accuracy(em_acts: dict[str, torch.Tensor], neutral_mean: torch.Tensor) -> float:
    """Leave-One-Out cosine nearest-centroid accuracy across 8 emotions at a single layer."""
    correct = 0
    total = 0
    for e_true in EMOTIONS:
        X = em_acts[e_true]  # [N_e, D]
        n = X.shape[0]
        for i in range(n):
            sample = F.normalize(X[i] - neutral_mean, dim=-1)
            best_e = None
            best_sim = -1e9
            for e_cand in EMOTIONS:
                Xc = em_acts[e_cand]
                if e_cand == e_true:
                    # exclude sample i
                    mean_c = (Xc.sum(dim=0) - X[i]) / (n - 1) - neutral_mean
                else:
                    mean_c = Xc.mean(dim=0) - neutral_mean
                sim = float(torch.dot(sample, F.normalize(mean_c, dim=-1)))
                if sim > best_sim:
                    best_sim = sim
                    best_e = e_cand
            if best_e == e_true:
                correct += 1
            total += 1
    return correct / max(total, 1)


def analyze_subspace(vecs: torch.Tensor) -> dict:
    """
    vecs: [E, D] emotion difference vectors at a single layer.
    Performs SVD (Emotions Where Art Thou) & VAD regression (E-STEER).
    """
    # Center across emotions
    V_mean = vecs.mean(dim=0, keepdim=True)
    Vc = vecs - V_mean
    U, S, Vh = torch.linalg.svd(Vc, full_matrices=False)
    var = (S ** 2)
    cum_var = torch.cumsum(var, dim=0) / (var.sum() + 1e-12)

    # Projections onto top 3 PCs: [E, 3]
    coords_pc = (U[:, :3] * S[:3]).numpy()
    vad = np.array([VAD_COORDS[e] for e in EMOTIONS], dtype=np.float32)  # [E, 3]

    # Correlation matrix between PC1..PC3 and V, A, D
    corr = np.zeros((3, 3), dtype=np.float32)
    for i in range(3):
        for j in range(3):
            c = np.corrcoef(coords_pc[:, i], vad[:, j])[0, 1]
            corr[i, j] = float(c) if not np.isnan(c) else 0.0

    # Fit linear mapping VAD (with intercept) -> Emotion Vector (Ridge regression)
    # and evaluate Leave-One-Emotion-Out cosine similarity!
    X_vad = np.concatenate([vad, np.ones((len(EMOTIONS), 1), dtype=np.float32)], axis=1)  # [E, 4]
    Y = vecs.numpy()  # [E, D]
    lam = 0.2
    loo_sims = []
    for idx in range(len(EMOTIONS)):
        mask = np.arange(len(EMOTIONS)) != idx
        Xt = X_vad[mask]
        Yt = Y[mask]
        reg = lam * np.eye(4, dtype=np.float32)
        reg[3, 3] = 0.0
        W = np.linalg.solve(Xt.T @ Xt + reg, Xt.T @ Yt)  # [4, D]
        pred = X_vad[idx] @ W
        true = Y[idx]
        sim = float(np.dot(pred, true) / (np.linalg.norm(pred) * np.linalg.norm(true) + 1e-9))
        loo_sims.append(sim)

    # Full fit W_vad: [4, D] -> W[:3] are the V, A, D basis vectors, W[3] is offset
    reg = lam * np.eye(4, dtype=np.float32)
    reg[3, 3] = 0.0
    W_full = np.linalg.solve(X_vad.T @ X_vad + reg, X_vad.T @ Y)  # [4, D]

    return {
        "singular_values": S.tolist(),
        "cum_var": cum_var.tolist(),
        "pc_vad_corr": corr.tolist(),
        "vad_loo_cosine_per_emotion": {EMOTIONS[i]: round(loo_sims[i], 4) for i in range(len(EMOTIONS))},
        "vad_loo_mean_cosine": float(np.mean(loo_sims)),
        "svd_basis": Vh[:4].clone(),          # [4, D]
        "vad_weights": torch.tensor(W_full, dtype=torch.float32),  # [4, D]
    }


@torch.no_grad()
def generate_steered(
    wrapper: QwenMemoryWrapper,
    prompt: str,
    layer_idx: int,
    steer_vec: torch.Tensor | None,
    alpha: float = 1.0,
    bypass_memory: bool = True,
    max_new_tokens: int = 72,
) -> str:
    wrapper.bypass_memory = bypass_memory
    wrapper.model.eval()
    handle = None
    if steer_vec is not None and alpha != 0.0:
        sv = steer_vec.to(device=wrapper.cfg.device, dtype=torch.float32)
        def steer_hook(_mod, _inp, out):
            if isinstance(out, tuple):
                h = out[0] + alpha * sv.to(out[0].dtype)
                return (h,) + tuple(out[1:])
            return out + alpha * sv.to(out.dtype)
        handle = wrapper.model.model.layers[layer_idx].register_forward_hook(steer_hook)

    try:
        out = wrapper.generate(prompt, max_new_tokens=max_new_tokens, update_memory=False)
    finally:
        if handle is not None:
            handle.remove()
    return out


def main():
    out_dir = ROOT / "emotion_lab"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_model_path = str(ROOT / "base_model" / "Qwen3.5-0.8B")
    ckpt_path = str(ROOT / "ckpt_local" / "v9big" / "unified_nested_L18_v9big_blank_mem.pt")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[device] {device}", flush=True)

    wrapper = load_v9big(base_model_path, ckpt_path, device)
    n_layers = wrapper.model.config.num_hidden_layers
    d_model = wrapper.model.config.hidden_size
    print(f"[model] Qwen3.5-0.8B | layers={n_layers}, d_model={d_model} | v9big memory at L12, L18, L22", flush=True)

    # Extract activations for EN and TH, on both Base (bypass_memory=True) and v9big (bypass_memory=False)
    results = {}
    saved_tensors = {}

    for mode_name, bypass in [("base", True), ("v9big", False)]:
        print(f"\n=== Extracting activations: {mode_name} (bypass_memory={bypass}) ===", flush=True)
        acts_en = {}
        acts_th = {}
        for cat in ["neutral"] + EMOTIONS:
            acts_en[cat] = extract_all_layers(wrapper, PROMPTS_EN[cat], bypass_memory=bypass)  # [8, L, D]
            acts_th[cat] = extract_all_layers(wrapper, PROMPTS_TH[cat], bypass_memory=bypass)  # [8, L, D]
        print(f"  Extracted {len(EMOTIONS)+1} categories x 16 prompts (EN+TH) across {n_layers} layers.", flush=True)

        layer_metrics = []
        best_layer = 0
        best_acc = -1.0
        best_vecs_both = None
        best_subspace = None

        vecs_all_layers = torch.zeros(n_layers, len(EMOTIONS), d_model)

        for li in range(n_layers):
            neu_en = acts_en["neutral"][:, li, :].mean(dim=0)
            neu_th = acts_th["neutral"][:, li, :].mean(dim=0)
            neu_both = torch.cat([acts_en["neutral"][:, li, :], acts_th["neutral"][:, li, :]], dim=0).mean(dim=0)

            em_en = {e: acts_en[e][:, li, :] for e in EMOTIONS}
            em_th = {e: acts_th[e][:, li, :] for e in EMOTIONS}
            em_both = {e: torch.cat([acts_en[e][:, li, :], acts_th[e][:, li, :]], dim=0) for e in EMOTIONS}

            v_en = torch.stack([em_en[e].mean(dim=0) - neu_en for e in EMOTIONS], dim=0)
            v_th = torch.stack([em_th[e].mean(dim=0) - neu_th for e in EMOTIONS], dim=0)
            v_both = torch.stack([em_both[e].mean(dim=0) - neu_both for e in EMOTIONS], dim=0)
            vecs_all_layers[li] = v_both

            acc_en = loo_centroid_accuracy(em_en, neu_en)
            acc_th = loo_centroid_accuracy(em_th, neu_th)
            acc_both = loo_centroid_accuracy(em_both, neu_both)

            # Cross-lingual alignment (cosine similarity between EN and TH emotion vectors)
            xling = F.cosine_similarity(v_en, v_th, dim=-1)
            xling_mean = float(xling.mean())

            sub = analyze_subspace(v_both)
            layer_metrics.append({
                "layer": li,
                "acc_en": round(acc_en, 4),
                "acc_th": round(acc_th, 4),
                "acc_both": round(acc_both, 4),
                "xling_cos_mean": round(xling_mean, 4),
                "xling_cos_per_emotion": {EMOTIONS[i]: round(float(xling[i]), 4) for i in range(len(EMOTIONS))},
                "svd_cum_var_top3": [round(x, 4) for x in sub["cum_var"][:5]],
                "vad_loo_cos": round(sub["vad_loo_mean_cosine"], 4),
                "pc_vad_corr": [[round(c, 3) for c in row] for row in sub["pc_vad_corr"]],
            })
            if acc_both > best_acc or (acc_both == best_acc and xling_mean > layer_metrics[best_layer]["xling_cos_mean"]):
                best_acc = acc_both
                best_layer = li
                best_vecs_both = v_both.clone()
                best_subspace = sub

        # Cross-layer alignment: cosine similarity of mean-normalized emotion vectors between layers
        flat_vecs = F.normalize(vecs_all_layers.reshape(n_layers, -1), dim=-1)
        cross_layer_sim = (flat_vecs @ flat_vecs.T).tolist()

        # Pairwise cosine similarity among the 8 emotions at best_layer
        vn = F.normalize(best_vecs_both, dim=-1)
        em_cos_mat = (vn @ vn.T).tolist()

        results[mode_name] = {
            "best_layer": best_layer,
            "best_acc_both": round(best_acc, 4),
            "best_layer_detail": layer_metrics[best_layer],
            "best_layer_vad_loo_per_emotion": best_subspace["vad_loo_cosine_per_emotion"],
            "emotion_cosine_matrix_at_best_layer": {
                EMOTIONS[i]: {EMOTIONS[j]: round(em_cos_mat[i][j], 3) for j in range(len(EMOTIONS))}
                for i in range(len(EMOTIONS))
            },
            "all_layers": layer_metrics,
            "cross_layer_sim_to_best": [round(cross_layer_sim[best_layer][li], 3) for li in range(n_layers)],
        }

        saved_tensors[mode_name] = {
            "best_layer": best_layer,
            "emotions": EMOTIONS,
            "vectors_all_layers": vecs_all_layers,       # [24, 8, 1024]
            "best_vectors": best_vecs_both,              # [8, 1024]
            "svd_basis": best_subspace["svd_basis"],     # [4, 1024]
            "vad_weights": best_subspace["vad_weights"], # [4, 1024]
        }

        print(f"  [{mode_name}] Best layer = L{best_layer} | LOO Acc (EN+TH) = {best_acc*100:.1f}% "
              f"(EN={layer_metrics[best_layer]['acc_en']*100:.1f}%, TH={layer_metrics[best_layer]['acc_th']*100:.1f}%) "
              f"| EN-TH cos = {layer_metrics[best_layer]['xling_cos_mean']:.3f} "
              f"| SVD top-3 var = {layer_metrics[best_layer]['svd_cum_var_top3'][:3]} "
              f"| VAD LOO cos = {layer_metrics[best_layer]['vad_loo_cos']:.3f}", flush=True)

    # Compare Base vs v9big emotion vectors at L12, L18, L22 and best_layer
    base_v = saved_tensors["base"]["vectors_all_layers"]
    v9_v = saved_tensors["v9big"]["vectors_all_layers"]
    base_vs_v9 = {}
    for li in range(n_layers):
        sims = F.cosine_similarity(base_v[li], v9_v[li], dim=-1)
        base_vs_v9[f"L{li}"] = round(float(sims.mean()), 4)
    results["base_vs_v9big_cosine_by_layer"] = base_vs_v9
    print("\n=== Base vs v9big Emotion Vector Cosine Similarity ===", flush=True)
    for li in [0, 6, 12, 15, 18, 20, 22, 23]:
        print(f"  L{li:2d}: {base_vs_v9[f'L{li}']:.4f}", flush=True)

    # -----------------------------------------------------------------------
    # 4. Bonus Test: Does v9big NestedMemory retain emotion across turns?
    # -----------------------------------------------------------------------
    print("\n=== Testing v9big Persistent Emotional State Across Turns ===", flush=True)
    best_l_v9 = saved_tensors["v9big"]["best_layer"]
    # Also check right after memory layers (L12, L18, L22)
    probe_layers = sorted(set([best_l_v9, 12, 18, 22]))
    neutral_followup = "วันนี้เป็นยังไงบ้าง เล่าให้ฟังหน่อย"

    # Measure baseline projection with blank memory
    blank_state = torch.load(ckpt_path, map_location=device, weights_only=False)
    h_blank = extract_all_layers(wrapper, [neutral_followup], bypass_memory=False)[0]  # [L, D]

    mem_persist = {}
    test_memories = {
        "joy_mem": "วันนี้ฉันดีใจมากที่สุดในชีวิตเลย ฉันเพิ่งสอบติดทุนที่ฝันไว้และทุกคนฉลองให้ฉันอย่างมีความสุข!",
        "sadness_mem": "วันนี้ฉันเสียใจและร้องไห้หนักมาก สุนัขที่รักมากที่สุดเพิ่งจากไป หัวใจฉันแตกสลายและโดดเดี่ยวมาก",
        "anger_mem": "วันนี้ฉันโกรธและโมโหมาก เพื่อนร่วมงานหักหลังและขโมยผลงานของฉันไปต่อหน้าต่อตา!",
        "fear_mem": "คืนนี้ฉันกลัวจนตัวสั่นไปหมด มีเสียงคนเดินตามในซอยมืดๆ หัวใจเต้นรัวด้วยความหวาดกลัว",
    }
    for mkey, mtext in test_memories.items():
        # Reset memory to blank
        wrapper.model.load_state_dict(blank_state, strict=False)
        wrapper.memorize_text(mtext)
        wrapper.memory.online_update = False
        for m in wrapper.extra_memories.values():
            m.online_update = False
        h_after = extract_all_layers(wrapper, [neutral_followup], bypass_memory=False)[0]  # [L, D]
        delta = h_after - h_blank  # [L, D]
        layer_proj = {}
        for li in probe_layers:
            d_l = F.normalize(delta[li], dim=-1)
            v_l = F.normalize(v9_v[li], dim=-1)  # [8, D]
            sims = (v_l @ d_l).tolist()
            layer_proj[f"L{li}"] = {
                "delta_norm": round(float(delta[li].norm()), 4),
                "cos_to_emotions": {EMOTIONS[i]: round(sims[i], 3) for i in range(len(EMOTIONS))},
            }
        mem_persist[mkey] = layer_proj
        top_l = f"L{18}"
        print(f"  [{mkey}] @L18 delta_norm={layer_proj[top_l]['delta_norm']} | "
              f"joy={layer_proj[top_l]['cos_to_emotions']['joy']:+.3f}, "
              f"sad={layer_proj[top_l]['cos_to_emotions']['sadness']:+.3f}, "
              f"ang={layer_proj[top_l]['cos_to_emotions']['anger']:+.3f}, "
              f"fear={layer_proj[top_l]['cos_to_emotions']['fear']:+.3f}", flush=True)

    results["v9big_memory_emotion_persistence"] = mem_persist

    # Reset memory to blank for steering tests
    wrapper.model.load_state_dict(blank_state, strict=False)
    wrapper.memory.online_update = False
    for m in wrapper.extra_memories.values():
        m.online_update = False

    # -----------------------------------------------------------------------
    # 5. Live Steering Tests (Single, Mixing, VAD) on Base and v9big
    # -----------------------------------------------------------------------
    print("\n=== Running Live Steering Tests ===", flush=True)
    steer_layer = saved_tensors["base"]["best_layer"]
    v_mat = saved_tensors["base"]["best_vectors"]  # [8, D]
    # Normalize each emotion vector to have the mean residual-scale norm of the extracted vectors
    # Using raw difference vector (natural scale) with calibrated multiplier alpha
    idx_map = {e: i for i, e in enumerate(EMOTIONS)}
    W_vad = saved_tensors["base"]["vad_weights"]  # [4, D]

    def vad_vec(v: float, a: float, d: float) -> torch.Tensor:
        x = torch.tensor([v, a, d, 1.0], dtype=torch.float32)
        return x @ W_vad

    steer_configs = [
        ("neutral (no steer)", None, 0.0),
        ("+joy (alpha=1.5)", v_mat[idx_map["joy"]], 1.5),
        ("+sadness (alpha=1.5)", v_mat[idx_map["sadness"]], 1.5),
        ("+anger (alpha=1.5)", v_mat[idx_map["anger"]], 1.5),
        ("+fear (alpha=1.5)", v_mat[idx_map["fear"]], 1.5),
        ("+calm (alpha=1.5)", v_mat[idx_map["calm"]], 1.5),
        ("mix: 0.5*joy + 0.5*fear (alpha=1.5)", 0.5 * v_mat[idx_map["joy"]] + 0.5 * v_mat[idx_map["fear"]], 1.5),
        ("VAD [+0.60, +0.50, +0.80] (alpha=1.5)", vad_vec(0.60, 0.50, 0.80), 1.5),
        ("VAD [-0.75, +0.75, -0.75] (alpha=1.5)", vad_vec(-0.75, 0.75, -0.75), 1.5),
    ]

    test_prompts = {
        "EN": "Tell me what you think about going for a walk outside tonight.",
        "TH": "ช่วยบอกหน่อยว่าคืนนี้ออกไปเดินเล่นข้างนอกดีไหม",
    }

    steering_outputs = {}
    for lang, pr in test_prompts.items():
        steering_outputs[lang] = {}
        print(f"\n--- Steering Prompt [{lang}]: {pr} (layer L{steer_layer}) ---", flush=True)
        for label, vec, alpha in steer_configs:
            out_base = generate_steered(wrapper, pr, steer_layer, vec, alpha=alpha, bypass_memory=True, max_new_tokens=64)
            steering_outputs[lang][label] = out_base
            short = out_base.replace("\n", " ")[:140]
            print(f"  [{label:36s}] {short}", flush=True)

    # Also test steering on v9big (bypass_memory=False) on TH prompt for direct comparison
    steering_outputs["TH_v9big"] = {}
    print(f"\n--- Steering Prompt [TH on v9big]: {test_prompts['TH']} (layer L{steer_layer}) ---", flush=True)
    for label, vec, alpha in steer_configs[:5] + [steer_configs[7]]:
        out_v9 = generate_steered(wrapper, test_prompts["TH"], steer_layer, vec, alpha=alpha, bypass_memory=False, max_new_tokens=64)
        steering_outputs["TH_v9big"][label] = out_v9
        short = out_v9.replace("\n", " ")[:140]
        print(f"  [{label:36s}] {short}", flush=True)

    results["steering_layer"] = steer_layer
    results["steering_outputs"] = steering_outputs

    # Save JSON report and .pt vector bank
    json_path = out_dir / "emotion_analysis_report.json"
    pt_path = out_dir / "emotion_vectors_v9big.pt"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    torch.save(saved_tensors, pt_path)
    print(f"\n[DONE] Report saved to: {json_path}")
    print(f"[DONE] Vectors saved to: {pt_path}")


if __name__ == "__main__":
    main()
