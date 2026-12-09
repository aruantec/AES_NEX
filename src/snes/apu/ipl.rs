//! Boot program mapped at $FFC0-$FFFF while CONTROL bit 7 is set.
//!
//! An original implementation of the documented upload protocol (not
//! the console's mask ROM): to the S-CPU it shows the same port values
//! and handshake, leaves [$0000] = last address, $0001-$00EF zeroed,
//! SP = $EF, and enters uploaded code with A = X = Y = 0. Entry points
//! $FFC0 (full restart) and $FFC9 (announce + wait for the first kick)
//! are where software expects them.
//!
//! ```text
//! FFC0  E8 00     mov  a,#$00
//! FFC2  CD EF     mov  x,#$EF
//! FFC4  BD        mov  sp,x
//! FFC5  C6        mov  (x),a          ; clear $EF..$01
//! FFC6  1D        dec  x
//! FFC7  D0 FC     bne  FFC5
//! FFC9  E8 AA     mov  a,#$AA         ; ready: ports 0/1 = $AA/$BB
//! FFCB  8D BB     mov  y,#$BB
//! FFCD  DA F4     movw $F4,ya
//! FFCF  E8 CC     mov  a,#$CC
//! FFD1  2E F4 FD  cbne $F4,FFD1       ; wait for the first kick
//! command:
//! FFD4  BA F6     movw ya,$F6         ; ports 2/3: address
//! FFD6  DA 00     movw $00,ya
//! FFD8  E4 F4     mov  a,$F4          ; kick
//! FFDA  F8 F5     mov  x,$F5          ; command (0 = execute)
//! FFDC  C4 F4     mov  $F4,a          ; acknowledge the kick
//! FFDE  F0 19     beq  FFF9
//! FFE0  8D 00     mov  y,#$00         ; block: index 0 first
//! FFE2  7E F4     cmp  y,$F4
//! FFE4  D0 FC     bne  FFE2
//! store:
//! FFE6  E4 F5     mov  a,$F5          ; data byte
//! FFE8  CB F4     mov  $F4,y          ; echo the index
//! FFEA  D7 00     mov  [$00]+y,a
//! FFEC  FC        inc  y
//! FFED  D0 02     bne  FFF1
//! FFEF  AB 01     inc  $01            ; next 256-byte page
//! next:
//! FFF1  7E F4     cmp  y,$F4
//! FFF3  F0 F1     beq  FFE6           ; port 0 = index: data
//! FFF5  10 FA     bpl  FFF1           ; port 0 behind index: wait
//! FFF7  2F DB     bra  FFD4           ; port 0 ahead: new command
//! FFF9  7D        mov  a,x            ; X = 0 here
//! FFFA  FD        mov  y,a
//! FFFB  1F 00 00  jmp  [!$0000+x]
//! FFFE  C0 FF     reset vector
//! ```
#[rustfmt::skip]
pub const BOOT: [u8; 64] = [
    0xE8, 0x00, 0xCD, 0xEF, 0xBD, 0xC6, 0x1D, 0xD0, 0xFC,
    0xE8, 0xAA, 0x8D, 0xBB, 0xDA, 0xF4,
    0xE8, 0xCC, 0x2E, 0xF4, 0xFD,
    0xBA, 0xF6, 0xDA, 0x00, 0xE4, 0xF4, 0xF8, 0xF5, 0xC4, 0xF4, 0xF0, 0x19,
    0x8D, 0x00, 0x7E, 0xF4, 0xD0, 0xFC,
    0xE4, 0xF5, 0xCB, 0xF4, 0xD7, 0x00, 0xFC, 0xD0, 0x02, 0xAB, 0x01,
    0x7E, 0xF4, 0xF0, 0xF1, 0x10, 0xFA, 0x2F, 0xDB,
    0x7D, 0xFD, 0x1F, 0x00, 0x00,
    0xC0, 0xFF,
];
