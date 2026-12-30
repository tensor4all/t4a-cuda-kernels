# CUDA QR positive gauge (#92)

Keep the existing phase buffer, ABI and per-element launch domains. Share the
scalar rules between fixed and dynamic rank. Extract the phase from the original
R diagonal; on application, write the R diagonal directly from its original
value rather than multiplying by the phase. Q and the rest of R still use the
phase; skip multiplication for identity to avoid spreading non-finite values.

Follow tlinalg-rs#170 (`70b525d1dc5d0b618ff64c3ec8130df66b4789dc`): halve both
finite components before retrying an overflowing hypot, retain the original
rounded norm for subnormals, and preserve off-axis non-finite diagonals. Test both
kernels in sequence against the pinned CPU expectations for all four dtypes.
