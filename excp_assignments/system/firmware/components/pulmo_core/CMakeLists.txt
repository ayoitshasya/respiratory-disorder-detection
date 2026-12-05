idf_component_register(
    SRCS "pulmo_dsp.c" "pulmo_tables.c" "pulmo_logic.c" "pulmo_session.c" "pulmo_json.c"
    INCLUDE_DIRS "include"
    REQUIRES esp_timer)
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -fno-math-errno)
