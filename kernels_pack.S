    .section .rodata
    .balign 8
    .global spasm_kernels_sppk_start
    .hidden spasm_kernels_sppk_start
spasm_kernels_sppk_start:
    .incbin "build/kernels.sppk"
    .global spasm_kernels_sppk_end
    .hidden spasm_kernels_sppk_end
spasm_kernels_sppk_end:
    .section .note.GNU-stack,"",@progbits
