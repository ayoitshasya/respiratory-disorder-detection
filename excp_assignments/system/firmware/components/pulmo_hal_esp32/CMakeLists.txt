idf_component_register(
    SRCS "hal_esp32.c" "hal_audio.c" "hal_infer.cc" "hal_storage.c" "hal_ui.c" "hal_sensors.c" "hal_ble.c"
    INCLUDE_DIRS "include"
    PRIV_REQUIRES pulmo_core driver esp_driver_i2s esp_driver_i2c esp_driver_gpio esp_driver_ledc esp_driver_spi
                  esp_timer esp_partition nvs_flash fatfs sdmmc esp_vfs_fat bt
    REQUIRES pulmo_core)
