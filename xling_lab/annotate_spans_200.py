"""
Deterministic, 100% verified annotation of exact value spans (`val_th`, `val_en`) and
2nd-person assistant answers/prefixes (`ans_th`, `ans_en`, `ans_prefix_th`, `ans_prefix_en`)
for all 200 pairs in personal_facts_200.jsonl.
"""
from __future__ import annotations

import json
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
PAIRS_FILE = OUT_DIR / "personal_facts_200.jsonl"

# (val_th, val_en, ans_th, ans_en) for IDs 0..199
SPANS: list[tuple[str, str, str, str]] = [
    # 0..14 name_nickname
    ("ต้น", "Ton", "คุณชื่อต้นครับ", "Your name is Ton."),
    ("บีม", "Beam", "เพื่อนเรียกคุณว่าบีมครับ", "Your friends call you Beam."),
    ("ฟ้า", "Fah", "ชื่อเล่นของคุณคือฟ้าครับ", "Your nickname is Fah."),
    ("นัท", "Nut", "ทุกคนเรียกคุณว่านัทครับ", "Everyone calls you Nut."),
    ("โบว์", "Bow", "หนูชื่อโบว์ค่ะ", "Your name is Bow."),
    ("พลอย", "Ploy", "คุณชื่อพลอยค่ะ", "Your name is Ploy."),
    ("วิน", "Win", "คุณชื่อวินครับ", "Your name is Win."),
    ("มิว", "Mew", "คนอื่นเรียกคุณว่ามิวครับ", "People call you Mew."),
    ("เจ", "Jay", "ชื่อของคุณคือเจครับ", "Your name is Jay."),
    ("แนน", "Nan", "เพื่อนที่ทำงานเรียกคุณว่าแนนค่ะ", "Work friends call you Nan."),
    ("อาร์ต", "Art", "คุณชื่ออาร์ตครับ", "Your name is Art."),
    ("เมย์", "May", "หนูมีชื่อเล่นว่าเมย์ค่ะ", "Your nickname is May."),
    ("กอล์ฟ", "Golf", "พี่ชายเรียกคุณว่ากอล์ฟครับ", "Your brother calls you Golf."),
    ("แอน", "Anne", "เรียกคุณว่าแอนค่ะ", "I should call you Anne."),
    ("แบงค์", "Bank", "คุณใช้ชื่อว่าแบงค์ครับ", "You go by the name Bank."),
    # 15..29 food_allergy_diet
    ("กุ้ง", "shrimp", "คุณแพ้กุ้งครับ", "You are allergic to shrimp."),
    ("ถั่วลิสง", "peanuts", "คุณทานถั่วลิสงไม่ได้ค่ะ", "You avoid peanuts."),
    ("นมวัว", "cows milk", "คุณแพ้นมวัวครับ", "You are allergic to cows milk."),
    ("เนื้อวัว", "beef", "คุณไม่ทานเนื้อวัวค่ะ", "You abstain from beef."),
    ("ผงชูรส", "monosodium glutamate", "คุณแพ้ผงชูรสครับ", "You must avoid monosodium glutamate."),
    ("กลูเตน", "gluten", "คุณทานอาหารที่ไม่มีกลูเตนค่ะ", "You must avoid gluten."),
    ("เนื้อหมู", "pork", "คุณไม่กินเนื้อหมูครับ", "You do not eat pork."),
    ("ไข่ไก่", "chicken eggs", "หนูแพ้ไข่ไก่ค่ะ", "You are allergic to chicken eggs."),
    ("ปู", "crab", "คุณทานปูไม่ได้ค่ะ", "You cannot eat crab."),
    ("แอลกอฮอล์", "alcohol", "คุณไม่ดื่มเครื่องดื่มที่มีแอลกอฮอล์ครับ", "You avoid beverages that contain alcohol."),
    ("เผ็ด", "spicy", "คุณทานเผ็ดไม่ได้ค่ะ", "You have trouble with spicy food."),
    ("สารกันบูด", "preservatives", "คุณแพ้สารกันบูดครับ", "You must be careful of preservatives."),
    ("น้ำผึ้ง", "honey", "คุณแพ้น้ำผึ้งค่ะ", "You are allergic to honey."),
    ("คาเฟอีน", "caffeine", "คุณไวต่อคาเฟอีนครับ", "The stimulant that affects you is caffeine."),
    ("หอย", "shellfish", "คุณแพ้หอยค่ะ", "You cannot eat shellfish."),
    # 30..44 pet_animal
    ("สีส้ม", "orange", "คุณเลี้ยงแมวสีส้มค่ะ", "You have an orange cat."),
    ("โกลเด้นรีทรีฟเวอร์", "Golden Retriever", "สุนัขของคุณเป็นพันธุ์โกลเด้นรีทรีฟเวอร์ครับ", "Your dog is a Golden Retriever."),
    ("เปอร์เซีย", "Persian", "แมวของคุณเป็นพันธุ์เปอร์เซียค่ะ", "You have a Persian cat."),
    ("พุดเดิ้ล", "Poodle", "สุนัขของคุณพันธุ์พุดเดิ้ลครับ", "Your dog's breed is Poodle."),
    ("แฮมสเตอร์", "hamster", "คุณเลี้ยงแฮมสเตอร์ค่ะ", "You keep a hamster."),
    ("สอง", "two", "คุณเลี้ยงกระต่ายสองตัวครับ", "You have two rabbits."),
    ("ปลากัด", "fighting fish", "คุณเลี้ยงปลากัดค่ะ", "You keep a fighting fish."),
    ("ไซบีเรียนฮัสกี้", "Siberian Husky", "หมาของคุณเป็นพันธุ์ไซบีเรียนฮัสกี้ครับ", "Your dog is a Siberian Husky."),
    ("สามสี", "calico", "แมวของคุณเป็นแมวสามสีค่ะ", "Your cat has a calico pattern."),
    ("ชิวาวา", "Chihuahua", "คุณเลี้ยงสุนัขพันธุ์ชิวาวาครับ", "You have a Chihuahua."),
    ("นกแก้ว", "parrot", "คุณเลี้ยงนกแก้วค่ะ", "You keep a parrot."),
    ("อิกัวน่า", "iguana", "คุณเลี้ยงอิกัวน่าครับ", "You have an iguana."),
    ("คอร์กี้", "Corgi", "สุนัขของคุณคือพันธุ์คอร์กี้ค่ะ", "Your dog's breed is Corgi."),
    ("เมนคูน", "Maine Coon", "แมวของคุณสายพันธุ์เมนคูนครับ", "Your cat is a Maine Coon."),
    ("เต่าญี่ปุ่น", "small", "คุณเลี้ยงเต่าญี่ปุ่นค่ะ", "You have a small turtle."),
    # 45..59 location_district
    ("บางรัก", "Bang Rak", "ออฟฟิศของคุณอยู่ที่เขตบางรักครับ", "Your office is located in Bang Rak."),
    ("เชียงใหม่", "Chiang Mai", "บ้านเกิดของคุณอยู่ที่จังหวัดเชียงใหม่ค่ะ", "Your hometown is in Chiang Mai."),
    ("สุขุมวิท", "Sukhumvit", "คุณย้ายมาอยู่แถวสุขุมวิทครับ", "You moved to the Sukhumvit area."),
    ("สยามสแควร์", "Siam Square", "คอนโดของหนูอยู่ใกล้กับสยามสแควร์ค่ะ", "Your condo is near Siam Square."),
    ("สาทร", "Sathorn", "ที่ทำงานของคุณอยู่ในย่านสาทรค่ะ", "Your workplace is in the Sathorn area."),
    ("นนทบุรี", "Nonthaburi", "บ้านของคุณอยู่ในเขตนนทบุรีครับ", "Your house is in Nonthaburi province."),
    ("ลาดพร้าว", "Lat Phrao", "คุณพักอยู่แถวลาดพร้าวค่ะ", "You have been living in the Lat Phrao area."),
    ("อารีย์", "Ari", "ร้านกาแฟของคุณเปิดอยู่ที่อารีย์ครับ", "Your coffee shop is in Ari."),
    ("ระยอง", "Rayong", "คุณทำงานอยู่ที่จังหวัดระยองครับ", "You work in Rayong."),
    ("ขอนแก่น", "Khon Kaen", "ครอบครัวของคุณอาศัยอยู่ที่ขอนแก่นค่ะ", "Your family lives in Khon Kaen."),
    ("รังสิต", "Rangsit", "หอพักของหนูอยู่ในรังสิตค่ะ", "Your dormitory is in Rangsit."),
    ("รัชดาภิเษก", "Ratchadapisek", "อพาร์ตเมนต์ของคุณอยู่ย่านรัชดาภิเษกครับ", "Your apartment is in the Ratchadapisek area."),
    ("หัวหิน", "Hua Hin", "บ้านพักตากอากาศของคุณอยู่ที่หัวหินค่ะ", "Your vacation home is in Hua Hin."),
    ("ทองหล่อ", "Thong Lo", "ร้านอาหารของคุณอยู่ที่ทองหล่อครับ", "Your restaurant is in Thong Lo."),
    ("ภูเก็ต", "Phuket", "โรงเรียนเก่าของหนูอยู่ในจังหวัดภูเก็ตค่ะ", "Your old school was in Phuket province."),
    # 60..74 job_profession
    ("ครูสอนภาษาไทย", "Thai language teacher", "คุณเป็นครูสอนภาษาไทยค่ะ", "You are a Thai language teacher."),
    ("เชฟ", "chef", "คุณทำงานเป็นเชฟครับ", "Your job is a chef."),
    ("หมอฟัน", "dentist", "คุณเป็นหมอฟันค่ะ", "Your profession is a dentist."),
    ("สถาปนิก", "architect", "คุณเป็นสถาปนิกครับ", "Your main profession is an architect."),
    ("พยาบาล", "nurse", "คุณทำงานเป็นพยาบาลค่ะ", "Your role is a nurse."),
    ("นิยายสยองขวัญ", "horror novel", "คุณเขียนนิยายสยองขวัญครับ", "You write horror novel stories."),
    ("นักบัญชี", "accountant", "คุณเป็นนักบัญชีค่ะ", "Your job title is an accountant."),
    ("วิศวกรโยธา", "civil engineer", "คุณทำงานเป็นวิศวกรโยธาครับ", "Your occupation is a civil engineer."),
    ("ช่างภาพ", "photographer", "คุณเป็นช่างภาพค่ะ", "Your job is a photographer."),
    ("พนักงานต้อนรับบนเครื่องบิน", "flight attendant", "คุณเป็นพนักงานต้อนรับบนเครื่องบินครับ", "Your profession is a flight attendant."),
    ("ทนายความ", "lawyer", "คุณเป็นทนายความค่ะ", "Your professional role is a lawyer."),
    ("เกษตรกร", "farmer", "คุณเป็นเกษตรกรครับ", "Your occupation is a farmer."),
    ("บรรณารักษ์", "librarian", "คุณทำงานเป็นบรรณารักษ์ค่ะ", "Your job is a librarian."),
    ("นักดนตรี", "musician", "คุณเป็นนักดนตรีครับ", "Your role is a musician."),
    ("พนักงานขายอสังหาริมทรัพย์", "real estate agent", "คุณเป็นพนักงานขายอสังหาริมทรัพย์ค่ะ", "You are a real estate agent."),
    # 75..89 drink_food_pref
    ("อเมริกาโน่เย็น", "iced Americano", "คุณชอบดื่มอเมริกาโน่เย็นค่ะ", "You usually like to drink iced Americano."),
    ("ข้าวเหนียวมะม่วง", "mango sticky rice", "ของหวานจานโปรดของคุณคือข้าวเหนียวมะม่วงค่ะ", "Your favorite dessert is mango sticky rice."),
    ("ผัดไทยกุ้งสด", "Pad Thai", "คุณชอบกินผัดไทยกุ้งสดค่ะ", "You like to order Pad Thai."),
    ("ลาเต้ร้อน", "hot latte", "กาแฟแก้วโปรดตอนเช้าของคุณคือลาเต้ร้อนครับ", "Your favorite morning coffee drink is hot latte."),
    ("ชาเขียวมัทฉะเย็น", "iced matcha green tea", "คุณชอบดื่มชาเขียวมัทฉะเย็นค่ะ", "You like drinking iced matcha green tea."),
    ("ข้าวกะเพราหมูสับไข่ดาว", "Thai basil minced pork with fried egg", "อาหารจานด่วนที่คุณชอบสั่งคือข้าวกะเพราหมูสับไข่ดาวครับ", "You like to order Thai basil minced pork with fried egg."),
    ("น้ำส้มคั้นสด", "fresh squeezed orange juice", "ตอนเช้าคุณดื่มน้ำส้มคั้นสดค่ะ", "You usually drink fresh squeezed orange juice."),
    ("ปูปลาร้ารสจัดจ้าน", "fermented fish", "คุณชอบส้มตำปูปลาร้ารสจัดจ้านค่ะ", "You like spicy papaya salad with fermented fish."),
    ("น้ำข้น", "creamy", "คุณชอบกินต้มยำกุ้งน้ำข้นครับ", "You prefer creamy Tom Yum Goong."),
    ("ชาไทยเย็น", "iced Thai milk tea", "เครื่องดื่มรสหวานที่คุณชอบคือชาไทยเย็นค่ะ", "Your favorite sweet drink is iced Thai milk tea."),
    ("ครัวซองต์เนยสด", "fresh butter croissant", "ขนมปังที่คุณชอบกินคือครัวซองต์เนยสดค่ะ", "You like to eat a fresh butter croissant."),
    ("สุกปานกลาง", "Medium rare", "คุณชอบสเต็กเนื้อแบบสุกปานกลางครับ", "You prefer Medium rare beef steak."),
    ("ราเมง", "ramen", "เมนูอาหารญี่ปุ่นที่คุณชอบคือราเมงค่ะ", "Your favorite Japanese dish is ramen."),
    ("ติ่มซำ", "dim sum", "คุณอยากไปกินติ่มซำครับ", "You like to eat dim sum."),
    ("ข้าวผัดปู", "crab fried rice", "เวลาไปทะเลคุณชอบสั่งข้าวผัดปูค่ะ", "You like ordering crab fried rice."),
    # 90..104 hobby_sport
    ("วันจันทร์", "Monday", "คุณชอบไปว่ายน้ำทุกเช้าวันจันทร์ครับ", "You usually go swimming on Monday."),
    ("กีตาร์โปร่ง", "acoustic guitar", "คุณชอบฝึกเล่นกีตาร์โปร่งค่ะ", "You like practicing acoustic guitar."),
    ("สวนสาธารณะ", "park", "คุณไปวิ่งจ็อกกิ้งที่สวนสาธารณะครับ", "You go jogging at the park."),
    ("อาหารไทย", "Thai dishes", "คุณชอบทำอาหารไทยค่ะ", "You like to cook Thai dishes."),
    ("สีน้ำ", "watercolors", "คุณชอบวาดรูปสีน้ำครับ", "You like painting watercolors."),
    ("โยคะ", "yoga", "คุณเข้าคลาสโยคะค่ะ", "You attend a yoga class."),
    ("วันพุธ", "Wednesday", "คุณไปแข่งเทนนิสทุกวันพุธครับ", "You go on Wednesday."),
    ("กล้องฟิล์ม", "film cameras", "คุณชอบสะสมกล้องฟิล์มค่ะ", "You like using film cameras."),
    ("บาสเกตบอล", "basketball", "คุณไปซ้อมชูตบาสเกตบอลครับ", "You practice shooting basketball."),
    ("นิยายสืบสวนสอบสวน", "mystery novels", "คุณชอบอ่านนิยายสืบสวนสอบสวนค่ะ", "You like reading mystery novels."),
    ("กุหลาบ", "rose", "คุณดูแลสวนกุหลาบครับ", "You tend to the rose garden."),
    ("สามเดือน", "three months", "คุณเริ่มเรียนมาได้สามเดือนค่ะ", "You have been learning for three months."),
    ("ชนบท", "countryside", "คุณชอบปั่นจักรยานในชนบทครับ", "You like cycling in the countryside."),
    ("ปีละสองครั้ง", "twice a year", "คุณไปเดินป่าปีนเขาอย่างน้อยปีละสองครั้งค่ะ", "You go at least twice a year."),
    ("หมากรุก", "chess", "คุณมักจะเล่นหมากรุกครับ", "You like to play chess."),
    # 105..119 birth_schedule_habit
    ("มกราคม", "January", "คุณเกิดในเดือนมกราคมค่ะ", "You were born in January."),
    ("พฤษภาคม", "May", "คุณเกิดในเดือนพฤษภาคมครับ", "You were born in May."),
    ("วันพุธ", "Wednesday", "คุณไปออกกำลังกายทุกเย็นวันพุธค่ะ", "You go to the gym every Wednesday."),
    ("หกโมงเช้า", "six", "คุณตื่นนอนตอนหกโมงเช้าครับ", "You wake up at six."),
    ("เที่ยงคืน", "midnight", "คุณเข้านอนตอนเที่ยงคืนค่ะ", "You go to bed at midnight."),
    ("วันเสาร์", "Saturday", "คุณไปตลาดนัดทุกเช้าวันเสาร์ครับ", "You go to the market on Saturday."),
    ("ตุลาคม", "October", "หนูเกิดในเดือนตุลาคมค่ะ", "You were born in October."),
    ("วันจันทร์", "Monday", "คุณเล่นโยคะทุกเช้าวันจันทร์ค่ะ", "You do yoga on Monday."),
    ("วันอังคาร", "Tuesday", "คุณซักผ้าทุกคืนวันอังคารครับ", "You do laundry on Tuesday."),
    ("วันศุกร์", "Friday", "คุณชอบดูหนังทุกคืนวันศุกร์ค่ะ", "You usually watch movies on Friday."),
    ("บ่าย", "afternoon", "คุณมักจะนอนกลางวันตอนบ่ายครับ", "You take a nap in the afternoon."),
    ("สิงหาคม", "August", "หนูเกิดในเดือนสิงหาคมค่ะ", "Your birth month is August."),
    ("วันพฤหัสบดี", "Thursday", "คุณไปห้องสมุดทุกวันพฤหัสบดีครับ", "You go to the library on Thursday."),
    ("เจ็ดโมงเช้า", "seven", "หนูตื่นนอนตอนเจ็ดโมงเช้าค่ะ", "You wake up at seven."),
    ("วันอาทิตย์", "Sunday", "คุณไปเยี่ยมครอบครัวทุกวันอาทิตย์ค่ะ", "You visit your family on Sunday."),
    # 120..129 family_relationship
    ("พยาบาล", "nurse", "พี่สาวของคุณทำงานเป็นพยาบาลค่ะ", "Your older sister works as a nurse."),
    ("ตกปลา", "fishing", "คุณพ่อของคุณชอบออกไปตกปลาครับ", "Your father likes to go fishing."),
    ("อังกฤษ", "England", "น้องชายของคุณเรียนต่อที่ประเทศอังกฤษค่ะ", "Your younger brother is studying in England."),
    ("คณิตศาสตร์", "mathematics", "ภรรยาของคุณสอนวิชาคณิตศาสตร์ครับ", "Your wife teaches mathematics."),
    ("ขนมไทย", "Thai desserts", "คุณแม่ของคุณชอบทำขนมไทยค่ะ", "Your mother likes making Thai desserts."),
    ("เหรียญทอง", "gold medal", "ลูกสาวของคุณได้เหรียญทองครับ", "Your daughter won a gold medal."),
    ("สวนสาธารณะ", "park", "สามีของคุณไปวิ่งที่สวนสาธารณะค่ะ", "Your husband goes jogging at the park."),
    ("อ่านหนังสือพิมพ์และจิบกาแฟ", "reading the newspaper and sipping coffee", "คุณปู่ของคุณชอบอ่านหนังสือพิมพ์และจิบกาแฟครับ", "Your grandfather likes reading the newspaper and sipping coffee."),
    ("นักบินอวกาศ", "astronaut", "ลูกชายของคุณอยากเป็นนักบินอวกาศค่ะ", "Your son wants to be an astronaut."),
    ("เย็บปักถักร้อย", "embroidery", "คุณย่าของคุณมีฝีมือในการเย็บปักถักร้อยครับ", "Your grandmother has embroidery skills."),
    # 130..139 travel_health_misc
    ("เกียวโต", "Kyoto", "คุณมีแผนจะเดินทางไปเที่ยวเมืองเกียวโตค่ะ", "You have plans to travel to Kyoto."),
    ("ความสูง", "heights", "คุณรู้สึกหวาดกลัวความสูงครับ", "You feel very afraid of heights."),
    ("โอ", "O", "คุณมีหมู่เลือดกรุ๊ปโอค่ะ", "You have blood type O."),
    ("วิตามินซี", "vitamin C", "คุณทานวิตามินซีค่ะ", "You take vitamin C."),
    ("แมงมุม", "spiders", "คุณรู้สึกกลัวแมงมุมครับ", "You feel afraid of spiders."),
    ("ลอนดอน", "London", "คุณจะเดินทางไปพักผ่อนที่เมืองลอนดอนค่ะ", "You will travel to relax in London."),
    ("เอ", "A", "คุณมีหมู่เลือดกรุ๊ปเอครับ", "You have blood type A."),
    ("แปด", "eight", "คุณพยายามดื่มน้ำเปล่าวันละแปดแก้วค่ะ", "You try to drink eight glasses."),
    ("ความมืด", "dark", "คุณมีความรู้สึกกลัวความมืดครับ", "You are afraid of the dark."),
    ("โซล", "Seoul", "คุณอยากไปเที่ยวกรุงโซลค่ะ", "You want to visit Seoul."),
    # 140..199 multifact_r2
    ("The Tree สุขุมวิท", "The Tree Sukhumvit", "คุณย้ายไปอยู่คอนโด The Tree สุขุมวิทครับ", "You moved into The Tree Sukhumvit condo."),
    ("โตเกียว", "Tokyo", "คุณจะไปเที่ยวโตเกียวครับ", "You are planning to visit Tokyo."),
    ("Butter Lab", "Butter Lab", "ร้านขนมของหนูชื่อ Butter Lab ค่ะ", "Your dessert shop is named Butter Lab."),
    ("Slow Morning", "Slow Morning", "คาเฟ่ที่คุณจะเปิดชื่อ Slow Morning ครับ", "The café is named Slow Morning."),
    ("ครัวคุณยายพุดซา", "Krua Khun Yai Pudsa", "ร้านของหนูชื่อครัวคุณยายพุดซาค่ะ", "Your bakery is named Krua Khun Yai Pudsa."),
    ("ผักชี", "cilantro", "คุณเกลียดผักชีค่ะ", "You hate cilantro."),
    ("2,500", "2,500", "เป้าหมายการออมเงินของคุณคือ 2,500 ค่ะ", "Your savings goal is 2,500."),
    ("14 ต.ค. ตอนบ่ายสาม", "Oct 14 at 3pm", "คุณมีนัดพบหมอฟันวันที่ 14 ต.ค. ตอนบ่ายสามค่ะ", "Your dentist appointment is on Oct 14 at 3pm."),
    ("40", "40", "คุณอยากจำกัดงบค่าอาหารไว้ที่ 40 ต่อสัปดาห์ครับ", "You want to spend 40 a week on food."),
    ("วันอังคาร", "Tuesday", "คุณมีสอบเคมีกลางเทอมวันอังคารค่ะ", "Your chem midterm is on Tuesday."),
    ("3 มีนาคม ตอน 10 โมงเช้า", "March 3 at 10am", "คุณมีนัดสัมภาษณ์งานวันที่ 3 มีนาคม ตอน 10 โมงเช้าค่ะ", "Your job interview is on March 3 at 10am."),
    ("พี่เจน", "Jane", "พี่ที่นั่งข้างๆ คุณชื่อพี่เจนครับ", "The colleague sitting next to you is named Jane."),
    ("Calculus 2", "Calculus 2", "คุณสอบแย่วิชา Calculus 2 ครับ", "You did the worst in Calculus 2."),
    ("Next.js 14", "Next.js 14", "โปรเจกต์ใหม่ของคุณใช้เฟรมเวิร์ก Next.js 14 ครับ", "Your new project uses Next.js 14."),
    ("SmartNotes", "SmartNotes", "โปรเจกต์ที่คุณกำลังแก้ไขอยู่ชื่อ SmartNotes ครับ", "The project you are fixing is called SmartNotes."),
    ("มะลิ", "Mali", "แมวของคุณชื่อมะลิค่ะ", "Your cat's name is Mali."),
    ("น้องมัทระ", "Mattra", "แมวของคุณชื่อน้องมัทระครับ", "Your cat's name is Mattra."),
    ("BloomNote", "BloomNote", "โปรเจกต์ส่วนตัวที่คุณกำลังทำชื่อ BloomNote ครับ", "Your personal project is called BloomNote."),
    ("Platinum 2", "Platinum 2", "คุณดันแรงค์ในเกมขึ้นไปถึง Platinum 2 ครับ", "You climbed to Rank Platinum 2."),
    ("Cross Hotel Osaka", "Cross Hotel Osaka", "คุณจองโรงแรม Cross Hotel Osaka ไว้ค่ะ", "You booked the Cross Hotel Osaka."),
    ("Steam Deck OLED", "Steam Deck OLED", "เครื่องเล่นเกมพกพาที่คุณซื้อคือรุ่น Steam Deck OLED ครับ", "You bought the Steam Deck OLED."),
    ("ฝุ่น", "dust", "คุณเป็นภูมิแพ้ฝุ่นค่ะ", "You are allergic to dust."),
    ("โบ๊ท", "Boat", "หมาของคุณชื่อโบ๊ทครับ", "Your dog's name is Boat."),
    ("ไม้ซีดาร์", "cedar", "คุณใช้ไม้ซีดาร์ครับ", "You are using cedar."),
    ("ร้านกาแฟบ้านไม้", "Baan Mai Coffee", "ร้านกาแฟที่คุณจะเปิดชื่อว่าร้านกาแฟบ้านไม้ครับ", "The coffee shop is called Baan Mai Coffee."),
    ("ฟ้า", "Fah", "เทรนเนอร์ที่คุณเจอชื่อฟ้าครับ", "The trainer is named Fah."),
    ("Hansen Moving Co.", "Hansen Moving Co.", "คุณจองบริษัทย้ายบ้าน Hansen Moving Co. ค่ะ", "You booked Hansen Moving Co."),
    ("ECON 203", "ECON 203", "คุณลงทะเบียนเรียนวิชารหัส ECON 203 ครับ", "You registered for ECON 203."),
    ("14 กันยายน", "September 14th", "คุณจะปิดดีลบ้านใหม่ในวันที่ 14 กันยายนค่ะ", "You close on the new house on September 14th."),
    ("สัตว์น้ำที่มีเปลือก", "shellfish", "คุณแพ้อาหารทะเลจำพวกสัตว์น้ำที่มีเปลือกครับ", "You are allergic to shellfish."),
    ("199 บาท", "199 baht", "โปรโมชั่นเปิดร้านของคุณราคา 199 บาทครับ", "Your store opening promotion is 199 baht."),
    ("Elden Ring", "Elden Ring", "คุณกำลังเล่นเกม Elden Ring ครับ", "You are playing Elden Ring."),
    ("The Winter Ledger", "The Winter Ledger", "คุณกำลังอ่านหนังสือเรื่อง The Winter Ledger ค่ะ", "You are reading The Winter Ledger."),
    ("PocketGarden", "PocketGarden", "โปรเจกต์เสริมของคุณชื่อว่า PocketGarden ค่ะ", "Your side project is called PocketGarden."),
    ("Sony WH-1000XM5", "Sony WH-1000XM5", "คุณซื้อหูฟัง Sony WH-1000XM5 ค่ะ", "You bought the Sony WH-1000XM5 headphones."),
    ("Nintendo Switch OLED", "Nintendo Switch OLED", "คุณมีเครื่องเกม Nintendo Switch OLED ค่ะ", "You have a Nintendo Switch OLED."),
    ("Eastside United", "Eastside United", "คุณเล่นฟุตบอลให้กับทีม Eastside United ค่ะ", "You play for the Eastside United team."),
    ("320", "320", "คุณตั้งงบค่าของชำไว้ที่ 320 ค่ะ", "Your grocery budget is 320."),
    ("The Last Terrace", "The Last Terrace", "คุณดูเรื่อง The Last Terrace ค่ะ", "You were watching The Last Terrace."),
    ("เบอร์เกอร์", "Burger", "น้องหมาของคุณชื่อเบอร์เกอร์ค่ะ", "Your dog's name is Burger."),
    ("กิออน", "Gion", "คุณพักอยู่ใกล้กับย่านกิออนค่ะ", "You are staying near the Gion district."),
    ("นมโอ๊ต", "oat milk", "คุณเปลี่ยนมาดื่มนมโอ๊ตค่ะ", "You switched to oat milk."),
    ("ลิสบอน", "Lisbon", "คุณกำลังจะเดินทางไปเที่ยวลิสบอนค่ะ", "You are traveling to Lisbon."),
    ("ปุ๊กปิ๊ก", "Pookpik", "พี่สาวของคุณชื่อว่าปุ๊กปิ๊กครับ", "Your older sister's name is Pookpik."),
    ("พีชคณิต", "algebra", "ข้อสอบของคุณคือวิชาพีชคณิตค่ะ", "Your quiz is the algebra quiz."),
    ("7", "7th", "คุณย้ายไปอยู่ที่ชั้น 7 ครับ", "You are moving to the 7th floor."),
    ("ฟิสิกส์", "physics", "คุณกำลังจะสอบวิชาฟิสิกส์ครับ", "You are taking a physics exam."),
    ("On bedding", "On bedding", "คุณสั่งผ้าปูที่นอนของแบรนด์ On bedding ครับ", "You ordered On bedding sheets."),
    ("ข้างสนามบิน", "next to the airport", "คุณย้ายเข้าคอนโดที่อยู่ข้างสนามบินครับ", "Your condo is next to the airport."),
    ("8", "8", "ทีมของคุณมีสมาชิกครบ 8 คนครับ", "Your team has 8 people."),
    ("ตึกแฮริงตันฮอลล์", "Harrington Hall", "การสอบจัดที่ตึกแฮริงตันฮอลล์ค่ะ", "Your calculus final is in Harrington Hall."),
    ("100,000 บาท", "100,000 Baht", "เป้าหมายการออมเงินของคุณคือ 100,000 บาทครับ", "Your savings goal is 100,000 Baht."),
    ("ญี่ปุ่น", "Japan", "คุณตั้งใจเก็บเงินไปทริปญี่ปุ่นค่ะ", "You are saving money to visit Japan."),
    ("Toyota Yaris Ativ 2024", "Toyota Yaris Ativ 2024", "รถที่คุณขับคือรุ่น Toyota Yaris Ativ 2024 ครับ", "You drive a Toyota Yaris Ativ 2024."),
    ("บิสกิต", "Biscuit", "สุนัขของคุณชื่อว่าบิสกิตค่ะ", "Your dog's name is Biscuit."),
    ("ตึกวิทยาเขตตะวันตก", "West Campus Building", "คุณมีสอบเคมีที่ตึกวิทยาเขตตะวันตกค่ะ", "Your chemistry exam is at the West Campus Building."),
    ("42B", "42B", "หมายเลขห้องเช่าใหม่ของคุณคือ 42B ค่ะ", "Your new apartment number is 42B."),
    ("21 มิถุนายน", "June 21", "คุณมีนัดตรวจฟันในวันที่ 21 มิถุนายนค่ะ", "Your dentist appointment is on June 21."),
    ("9", "9th", "คุณจะปิดดีลเรื่องบ้านในวันที่ 9 ค่ะ", "You close on the house on the 9th."),
    ("เกรดพิธีการ", "Ceremonial", "คุณสั่งมัทฉะเกรดพิธีการค่ะ", "You ordered Ceremonial grade matcha."),
]

# Extra aliases for flexible generation recall evaluation (e.g., synonyms / alternate spellings)
EXTRA_ALIASES_EN: dict[int, list[str]] = {
    13: ["anne", "ann"],
    15: ["shrimp", "prawn", "prawns"],
    16: ["peanut", "peanuts"],
    17: ["cow's milk", "cows milk", "dairy", "milk"],
    19: ["msg", "monosodium glutamate"],
    22: ["egg", "eggs", "chicken eggs"],
    26: ["preservative", "preservatives"],
    30: ["orange", "ginger"],
    35: ["two", "2"],
    36: ["fighting fish", "betta"],
    44: ["small", "japanese", "turtle"],
    45: ["bang rak", "bangrak"],
    49: ["sathorn", "sathon"],
    51: ["lat phrao", "ladprao", "latphrao"],
    56: ["ratchadapisek", "ratchada", "ratchadaphisek"],
    58: ["thong lo", "thonglor"],
    60: ["thai teacher", "thai language teacher", "teacher"],
    69: ["flight attendant", "cabin crew"],
    75: ["iced americano", "americano"],
    79: ["matcha", "iced matcha"],
    80: ["pad krapow", "kra pao", "basil minced pork", "thai basil"],
    81: ["orange juice"],
    83: ["creamy", "thick"],
    84: ["thai tea", "thai milk tea"],
    85: ["croissant", "butter croissant"],
    86: ["medium rare", "medium-rare", "medium"],
    93: ["thai", "thai food", "thai dishes"],
    94: ["watercolor", "watercolors", "watercolour"],
    97: ["film", "film camera", "film cameras"],
    99: ["mystery", "detective", "mystery novels"],
    101: ["three months", "3 months"],
    103: ["twice", "two times", "2 times"],
    108: ["six", "6", "6 am", "6:00"],
    118: ["seven", "7", "7 am", "7:00"],
    134: ["spider", "spiders"],
    137: ["eight", "8"],
    144: ["krua khun yai pudsa", "pudsa"],
    145: ["cilantro", "coriander"],
    147: ["oct 14", "october 14"],
    150: ["march 3", "mar 3"],
    151: ["jane"],
    156: ["mattra", "matra"],
    164: ["baan mai", "ban mai"],
    168: ["september 14", "sep 14", "14 september"],
    170: ["199"],
    181: ["oat", "oat milk"],
    183: ["pookpik", "pukpik"],
    185: ["7", "7th", "seven"],
    190: ["harrington"],
    191: ["100,000", "100000"],
    197: ["june 21", "jun 21"],
    198: ["9", "9th", "nine"],
}

EXTRA_ALIASES_TH: dict[int, list[str]] = {
    30: ["สีส้ม", "ส้ม"],
    35: ["สอง", "2"],
    44: ["เต่าญี่ปุ่น", "ญี่ปุ่น"],
    60: ["ครูสอนภาษาไทย", "ครู"],
    69: ["พนักงานต้อนรับบนเครื่องบิน", "แอร์โฮสเตส", "สจ๊วต"],
    75: ["อเมริกาโน่เย็น", "อเมริกาโน่"],
    77: ["ผัดไทยกุ้งสด", "ผัดไทย"],
    78: ["ลาเต้ร้อน", "ลาเต้"],
    79: ["ชาเขียวมัทฉะเย็น", "มัทฉะ", "ชาเขียว"],
    80: ["ข้าวกะเพราหมูสับไข่ดาว", "กะเพราหมูสับ", "กะเพรา"],
    81: ["น้ำส้มคั้นสด", "น้ำส้ม"],
    82: ["ปูปลาร้ารสจัดจ้าน", "ปูปลาร้า"],
    84: ["ชาไทยเย็น", "ชาไทย"],
    85: ["ครัวซองต์เนยสด", "ครัวซองต์"],
    101: ["สามเดือน", "3 เดือน"],
    108: ["หกโมงเช้า", "6 โมงเช้า", "06:00"],
    118: ["เจ็ดโมงเช้า", "7 โมงเช้า", "07:00"],
    137: ["แปด", "8"],
    146: ["2,500", "2500"],
    147: ["14 ต.ค.", "14 ตุลาคม"],
    150: ["3 มีนาคม", "3 มี.ค."],
    151: ["พี่เจน", "เจน"],
    156: ["น้องมัทระ", "มัทระ"],
    163: ["ไม้ซีดาร์", "ซีดาร์"],
    164: ["ร้านกาแฟบ้านไม้", "บ้านไม้"],
    168: ["14 กันยายน", "14 ก.ย."],
    169: ["สัตว์น้ำที่มีเปลือก", "หอย", "กุ้ง"],
    170: ["199"],
    181: ["นมโอ๊ต", "โอ๊ต"],
    190: ["แฮริงตันฮอลล์", "ตึกแฮริงตันฮอลล์"],
    191: ["100,000", "แสน"],
    197: ["21 มิถุนายน", "21 มิ.ย."],
}


def main():
    rows = [json.loads(l) for l in open(PAIRS_FILE, encoding="utf-8")]
    assert len(rows) == 200 and len(SPANS) == 200

    raw_tok = Tokenizer.from_file(str(ROOT / "base_model" / "Qwen3.5-0.8B" / "tokenizer.json"))
    plain_th_pos0 = 0
    plain_en_pos0 = 0
    out_rows = []

    for i, r in enumerate(rows):
        assert r["id"] == i
        val_th, val_en, ans_th, ans_en = SPANS[i]
        assert val_th in r["th"], f"Row {i}: {val_th!r} not in {r['th']!r}"
        assert val_en in r["en"], f"Row {i}: {val_en!r} not in {r['en']!r}"
        assert val_th in ans_th and ans_th.index(val_th) > 0, f"Row {i} bad ans_th: {ans_th!r}"
        assert val_en in ans_en and ans_en.index(val_en) > 0, f"Row {i} bad ans_en: {ans_en!r}"

        # Check tokenizer offsets and ensure pre-val token strictly precedes val_th / val_en
        c0_th = r["th"].index(val_th)
        enc_th = raw_tok.encode(r["th"], add_special_tokens=False)
        t0_th = next(ti for ti, (a, b) in enumerate(enc_th.offsets) if b > c0_th)
        if t0_th == 0:
            plain_th_pos0 += 1
        else:
            assert enc_th.offsets[t0_th - 1][1] <= c0_th

        c0_en = r["en"].index(val_en)
        enc_en = raw_tok.encode(r["en"], add_special_tokens=False)
        t0_en = next(ti for ti, (a, b) in enumerate(enc_en.offsets) if b > c0_en)
        if t0_en == 0:
            plain_en_pos0 += 1
        else:
            assert enc_en.offsets[t0_en - 1][1] <= c0_en

        # Check answer prefix offsets
        ac0_th = ans_th.index(val_th)
        aenc_th = raw_tok.encode(ans_th, add_special_tokens=False)
        at0_th = next(ti for ti, (a, b) in enumerate(aenc_th.offsets) if b > ac0_th)
        assert at0_th > 0 and aenc_th.offsets[at0_th - 1][1] <= ac0_th, f"Row {i} ans_th token leak"

        ac0_en = ans_en.index(val_en)
        aenc_en = raw_tok.encode(ans_en, add_special_tokens=False)
        at0_en = next(ti for ti, (a, b) in enumerate(aenc_en.offsets) if b > ac0_en)
        assert at0_en > 0 and aenc_en.offsets[at0_en - 1][1] <= ac0_en, f"Row {i} ans_en token leak"

        nr = dict(r)
        nr["val_th"] = val_th
        nr["val_en"] = val_en
        nr["ans_th"] = ans_th
        nr["ans_en"] = ans_en
        nr["ans_prefix_th"] = ans_th[:ac0_th]
        nr["ans_prefix_en"] = ans_en[:ac0_en]
        nr["aliases_th"] = list(dict.fromkeys([val_th] + EXTRA_ALIASES_TH.get(i, [])))
        nr["aliases_en"] = list(dict.fromkeys([val_en.lower()] + [x.lower() for x in EXTRA_ALIASES_EN.get(i, [])]))
        out_rows.append(nr)

    with open(PAIRS_FILE, "w", encoding="utf-8") as f:
        for nr in out_rows:
            f.write(json.dumps(nr, ensure_ascii=False) + "\n")

    print(
        f"[DONE] Verified 200/200 pairs in {PAIRS_FILE} with ZERO value leakage into t-1! "
        f"(plain sentence-initial val count: th={plain_th_pos0}, en={plain_en_pos0})",
        flush=True,
    )


if __name__ == "__main__":
    main()
