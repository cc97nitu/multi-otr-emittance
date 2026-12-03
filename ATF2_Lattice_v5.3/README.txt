# command to replace WIRE by DRIFT
sed 's/WIRE/DRIFT/g' ATF2_EXT_FF_v5.2.twiss_v0 > ATF2_EXT_FF_v5.2.twiss


# elements_patched
manually install octupoles based on New_Multipoles2/LER_Quad/ATF2_OCTS_v2/ATF2_v5.1.saveline_new3octs.madx
revisited octupoles based on images from the ATF2 tunnel -> weak OCT2 in front of final doublet (position guessed), strong OCT1 at expected location

SK1FF has moved since v5.1 -> OCT2 has moved to which exact position ??

QF13X and QF15X connected to same power supply according to Okugi-san -> patched k1l for QF13X
