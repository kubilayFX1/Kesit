cmake_minimum_required(VERSION 3.22)
project(Kesit VERSION 0.1.0)
set(CMAKE_CXX_STANDARD 17)
include(FetchContent)
FetchContent_Declare(JUCE GIT_REPOSITORY https://github.com/juce-framework/JUCE.git GIT_TAG 8.0.4)
FetchContent_MakeAvailable(JUCE)

# Bundle the display and UI typefaces so the plugin looks identical on every PC.
set(KESIT_FONT_DIR "${CMAKE_BINARY_DIR}/KesitFonts")
file(MAKE_DIRECTORY "${KESIT_FONT_DIR}")
file(DOWNLOAD
  "https://raw.githubusercontent.com/google/fonts/main/ofl/oxanium/Oxanium%5Bwght%5D.ttf"
  "${KESIT_FONT_DIR}/Oxanium.ttf" STATUS OXANIUM_STATUS TLS_VERIFY ON)
file(DOWNLOAD
  "https://raw.githubusercontent.com/google/fonts/main/ofl/rajdhani/Rajdhani-Regular.ttf"
  "${KESIT_FONT_DIR}/Rajdhani-Regular.ttf" STATUS RAJDHANI_REG_STATUS TLS_VERIFY ON)
file(DOWNLOAD
  "https://raw.githubusercontent.com/google/fonts/main/ofl/rajdhani/Rajdhani-SemiBold.ttf"
  "${KESIT_FONT_DIR}/Rajdhani-SemiBold.ttf" STATUS RAJDHANI_BOLD_STATUS TLS_VERIFY ON)
file(DOWNLOAD
  "https://raw.githubusercontent.com/google/fonts/main/ofl/rajdhani/OFL.txt"
  "${KESIT_FONT_DIR}/OFL.txt" STATUS FONT_LICENSE_STATUS TLS_VERIFY ON)
foreach(FONT_STATUS OXANIUM_STATUS RAJDHANI_REG_STATUS RAJDHANI_BOLD_STATUS FONT_LICENSE_STATUS)
  list(GET ${FONT_STATUS} 0 FONT_RESULT)
  if(NOT FONT_RESULT EQUAL 0)
    message(FATAL_ERROR "KESIT font download failed: ${FONT_STATUS} = ${${FONT_STATUS}}")
  endif()
endforeach()
juce_add_binary_data(KesitFonts
  SOURCES
    "${KESIT_FONT_DIR}/Oxanium.ttf"
    "${KESIT_FONT_DIR}/Rajdhani-Regular.ttf"
    "${KESIT_FONT_DIR}/Rajdhani-SemiBold.ttf"
  HEADER_NAME BinaryData.h
  NAMESPACE BinaryData)

juce_add_plugin(Kesit FORMATS VST3 PRODUCT_NAME "Kesit"
  PLUGIN_MANUFACTURER_CODE Kst1 PLUGIN_CODE Kst2)
target_sources(Kesit PRIVATE Source/Plugin.cpp)
target_compile_definitions(Kesit PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0)
if(MSVC)
  target_compile_options(Kesit PUBLIC /utf-8)
endif()
target_link_libraries(Kesit PRIVATE juce::juce_audio_utils KesitFonts PUBLIC juce::juce_recommended_config_flags)
